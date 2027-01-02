"""Lo que comparten las peticiones: el índice, el generador y el turno para usarlo."""
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from threading import Condition
from types import SimpleNamespace
from typing import Callable

from src.asking import (NO_SOURCES_NOTICE, TRUNCATED_NOTICE, file_left_out_notice, manuals_retriever,
                        without_manuals_notice)
from src.embeddings.vector_store import VectorStore
from src.generation.base import Abandoned, Cancellation, Exchange, GenerationConfig, Mode
from src.index_access import NoManualsError, empty_index_error, open_index
from src.model_choice import installed_models, is_same_model
from src.model_paths import generator_engine, generator_model, model_settings
from src.project import ProjectRetriever
from src.sync import is_partial

# (nombre del evento, datos)
Emit = Callable[[str, dict], None]
# Segundos que se espera a Ollama para decir el estado.
STATE_TIMEOUT = 1
NO_MANUALS = ("No hay índice de manuales o está vacío. Sube documentos con "
              "PUT /api/documentos/<ruta>; con GET /api/documentos se ve cuáles están listos "
              "para preguntar.")


class Assistant:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        # El índice y el embedder se usan desde un solo hilo: no admiten accesos a la vez.
        self._index = ThreadPoolExecutor(max_workers=1, thread_name_prefix="index")
        self._store = None
        self._manuals = None
        self._words_outdated = False  # la búsqueda por palabras no ve aún los últimos cambios
        # Lo indexado, para no recorrer el índice en cada consulta; None hasta leerlo.
        self._documents: dict | None = None
        # ponytail: se genera de una respuesta en una; dos modelos a la vez no caben en la gráfica.
        self._queue: deque = deque()  # por orden de llegada; responde la primera
        self._turn = Condition()
        self._generator = None
        self._settings = None

    def close(self) -> None:
        self._index.submit(self._close_index).result()
        self._index.shutdown()

    def submit(self, task, *args):
        return self._index.submit(task, *args)

    def on_index(self, task, *args):
        """Ejecuta `task` en el hilo del índice, después de lo que haya pendiente, y lo espera."""
        return self.submit(task, *args).result()

    # Estas, hasta `fragments`, solo desde una tarea de ese hilo.

    def indexed_documents(self) -> dict:
        """Como `VectorStore.list_documents()`, sin modificarlo: es la relación que se guarda."""
        if self._documents is None:
            try:
                self._documents = self._open_store().list_documents()
            except NoManualsError:
                return {}
            self._hide_partial()
        return self._documents

    def embed(self, texts: list[str]) -> list:
        return self.load_manuals().embedder.embed_passages(texts)

    # El índice se escribe solo con estas tres, por tandas: mientras un documento no está
    # entero no se busca, ni su versión anterior ni la nueva.

    def start_change(self, document_id: str) -> list:
        """Deja de buscar un documento y devuelve sus puntos, para borrarlos."""
        document = self.indexed_documents().get(document_id)
        if not document:
            return []
        document["document_chunks"] = -1  # a medias aunque aún no se haya borrado nada
        self._hide_partial()
        self._words_outdated = True
        return list(document["ids"])

    def delete_points(self, document_id: str, ids: list) -> None:
        with self._writing(document_id) as documents:
            self._store.delete_points(ids)
            document = documents[document_id]
            deleted = set(ids)
            document["ids"] = [id_ for id_ in document["ids"] if id_ not in deleted]
            document["chunks"] = len(document["ids"])
            if not document["ids"]:
                del documents[document_id]

    def add_chunks(self, document_id: str, chunks: list, vectors: list, payload: dict) -> None:
        """Una tanda de un documento; `payload` dice cuántos fragmentos tendrá entero."""
        self._open_store(create=True)
        with self._writing(document_id) as documents:
            ids = self._store.add_chunks(chunks, vectors, payload)
            ids = documents.get(document_id, {}).get("ids", []) + ids
            documents[document_id] = {"source": chunks[0].source, "chunks": len(ids), "ids": ids,
                                      **payload}
        if len(ids) == payload["document_chunks"]:
            self._words_outdated = True

    @contextmanager
    def _writing(self, document_id: str):
        # Se olvida antes de escribir: si algo falla a medias, se vuelve a leer del índice.
        documents = self.indexed_documents()
        self._documents = None
        self._store.hidden.setdefault(document_id, 0)
        yield documents
        self._documents = documents
        self._hide_partial()

    def _hide_partial(self) -> None:
        self._store.hidden = {id_: document["chunks"]
                              for id_, document in self._documents.items() if is_partial(document)}

    def close_unused_index(self) -> None:
        if not self._manuals:
            self._close_index()

    def fragments(self, question: str, project: ProjectRetriever | None) -> dict:
        retriever, notices = self._retriever(project)
        results = retriever.search_hybrid(question, limit=GenerationConfig.max_rag_chunks)
        notices += project.notices if project else []
        return {"fragmentos": [{**_location(r.payload), "texto": r.content.rstrip()}
                               for r in results],
                "avisos": notices}

    def answer(self, question: str, mode: Mode, project: ProjectRetriever | None,
               history: list[Exchange], cancel: Cancellation, emit: Emit) -> None:
        """Emite `aviso`, `token` y, al final, `fin`. Si se cancela, lo deja sin más."""
        if project:
            project.before_each_file = cancel.raise_if_cancelled
        with suppress(Abandoned), self._taking_turn(cancel, emit):
            cancel.raise_if_cancelled()
            # Aquí y no arriba: el estado y los fragmentos no cargan nada del generador.
            from src.generation.pipeline import RAGGenerator

            retriever, notices = self._retriever(project)
            for notice in notices:
                emit("aviso", {"texto": notice})
            llm, counter, config = self._load_generator()
            generator = RAGGenerator(retriever, _cancellable(llm, cancel), counter, config)
            searched = False

            def emit_search_notices():  # los de la búsqueda, antes de la respuesta
                nonlocal searched
                for notice in project.notices if project and not searched else []:
                    emit("aviso", {"texto": notice})
                searched = True

            for kind, value in generator.answer_stream(question, mode, history):
                if cancel.cancelled:
                    return
                emit_search_notices()
                if kind == "token":
                    emit("token", {"texto": value})
                    continue
                if not value.sources:
                    emit("aviso", {"texto": NO_SOURCES_NOTICE})
                if notice := file_left_out_notice(project, value):
                    emit("aviso", {"texto": notice})
                if llm.truncated:
                    emit("aviso", {"texto": TRUNCATED_NOTICE})
                emit("fin", {"respuesta": value.answer, "fuentes": [
                    {"ref": source["ref"], **_location(source)} for source in value.sources]})

    @contextmanager
    def _taking_turn(self, cancel: Cancellation, emit: Emit):
        """Espera a que acaben las preguntas anteriores, o a que se cancele esta."""
        ticket = object()
        with self._turn:
            self._queue.append(ticket)
            if self._queue[0] is not ticket:
                emit("aviso", {"texto": "Hay otra pregunta en marcha; empiezo cuando termine."})
                while self._queue[0] is not ticket and not cancel.cancelled:
                    self._turn.wait(0.1)
        try:
            yield
        finally:
            with self._turn:
                self._queue.remove(ticket)
                self._turn.notify_all()

    def _retriever(self, project: ProjectRetriever | None):
        """Dónde buscar y lo que hay que avisar."""
        try:
            self.on_index(self._open_manuals)
        except NoManualsError:
            # El consejo de la terminal (`scripts.ingest`) no vale: el índice es del servidor.
            exc = NoManualsError(NO_MANUALS)
            if not project:
                raise exc from None
            return project, [without_manuals_notice(exc)]
        on_index_thread = SimpleNamespace(search_hybrid=lambda *args, **options: self.on_index(
            partial(self._search, *args, **options)))
        if not project:
            return on_index_thread, []
        project.manuals = on_index_thread
        return project, []

    def _open_store(self, create: bool = False):
        if not self._store:
            try:
                self._store = open_index(self.index_dir)
            except NoManualsError:
                if not create:
                    raise
                self._store = VectorStore(persist_dir=str(self.index_dir))
        return self._store

    def load_manuals(self):
        """El buscador de los manuales, aunque el índice aún esté vacío o no exista."""
        # Sin documentos no se guarda nada: se vuelve a mirar en la siguiente pregunta.
        if not self._manuals:
            store = self._open_store(create=True)
            self.indexed_documents()  # antes de buscar: lo que quedó a medias no se busca
            self._manuals = manuals_retriever(store)
            self._words_outdated = False
        return self._manuals

    def _open_manuals(self):
        """Comprueba que hay dónde buscar."""
        self.indexed_documents()
        if not self._open_store().count():
            raise empty_index_error(self.index_dir)
        self.load_manuals()

    def _search(self, *args, **options):
        if self._words_outdated:  # aquí y no tras cada documento: rehacerla cuesta
            self._manuals.refresh()
            self._words_outdated = False
        return self._manuals.search_hybrid(*args, **options)

    def _close_index(self) -> None:
        if self._store:
            self._store.close()
            self._store = self._manuals = self._documents = None

    def _load_generator(self):
        """El generador de la configuración actual; solo se carga de nuevo si cambia."""
        from src.generation.engine import load_generator

        settings = model_settings()
        if self._generator is None or settings != self._settings:
            self._generator = None  # libera la gráfica antes de cargar otro
            self._generator, self._settings = load_generator(), settings
        return self._generator


def state() -> dict:
    """El modelo configurado y si se le puede preguntar ahora."""
    engine = model = None
    try:
        engine, model = generator_engine(), generator_model()
        available, detail = _availability(engine, model)
    except (RuntimeError, ValueError, OSError) as exc:
        available, detail = False, str(exc)
    return {"motor": engine, "modelo": model, "disponible": available, "detalle": detail}


def _availability(engine: str, model: str) -> tuple[bool, str | None]:
    """Si se puede preguntar y lo que conviene saber."""
    # nvidia-smi y no torch.cuda: importar torch tarda segundos.
    if engine == "transformers" and not shutil.which("nvidia-smi"):
        return False, "Transformers necesita una gráfica NVIDIA y no se encuentra ninguna."
    installed = installed_models(engine, **({"timeout": STATE_TIMEOUT} if engine == "ollama" else {}))
    if any(is_same_model(m.name, model) for m in installed):
        return True, None
    if engine == "ollama":
        return False, (f"El modelo '{model}' no está descargado en Ollama. "
                       f"Descárgalo con: ollama pull {model}")
    return True, f"El modelo '{model}' no está descargado; se descargará con la primera pregunta."


def _cancellable(llm, cancel: Cancellation):
    return SimpleNamespace(generate_stream=lambda messages, **options: llm.generate_stream(
        messages, cancel=cancel, **options))


def _location(source: dict) -> dict:
    return {"archivo": source["source"], "linea_inicial": source.get("start_line"),
            "linea_final": source.get("end_line"),
            "origen": "proyecto" if source.get("origin") == "project" else "manual"}
