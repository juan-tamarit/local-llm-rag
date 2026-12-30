"""Lo que comparten las peticiones: el índice, el generador y el turno para usarlo."""
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Condition
from types import SimpleNamespace
from typing import Callable

from src.asking import (NO_SOURCES_NOTICE, file_left_out_notice, manuals_retriever,
                        without_manuals_notice)
from src.generation.base import Abandoned, Cancellation, Exchange, GenerationConfig, Mode
from src.index_access import NoManualsError, open_index
from src.model_choice import installed_models, is_same_model
from src.model_paths import generator_engine, generator_model, model_settings
from src.project import ProjectRetriever

# (nombre del evento, datos)
Emit = Callable[[str, dict], None]
TRUNCATED_NOTICE = ("la respuesta está incompleta: ha llegado al límite de longitud. Sube "
                    "`respuesta` en la configuración.")
# Segundos que se espera a Ollama para decir el estado.
STATE_TIMEOUT = 1


class Assistant:
    def __init__(self, index_dir: Path):
        self.index_dir = index_dir
        # El índice y el embedder se usan desde un solo hilo: no admiten accesos a la vez.
        self._index = ThreadPoolExecutor(max_workers=1, thread_name_prefix="index")
        self._store = None
        self._manuals = None
        # ponytail: se genera de una respuesta en una; dos modelos a la vez no caben en la gráfica.
        self._queue: deque = deque()  # por orden de llegada; responde la primera
        self._turn = Condition()
        self._generator = None
        self._settings = None

    def close(self) -> None:
        self._index.submit(self._close_index).result()
        self._index.shutdown()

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
            manuals = self._index.submit(self._open_manuals).result()
        except NoManualsError as exc:
            if not project:
                raise
            return project, [without_manuals_notice(exc)]
        on_index_thread = SimpleNamespace(search_hybrid=lambda *args, **options: self._index.submit(
            manuals.search_hybrid, *args, **options).result())
        if not project:
            return on_index_thread, []
        project.manuals = on_index_thread
        return project, []

    def _open_manuals(self):
        # Sin manuales no se guarda nada: se vuelve a mirar en la siguiente pregunta.
        if not self._manuals:
            store = open_index(self.index_dir)
            try:
                self._manuals = manuals_retriever(store)
            except BaseException:
                store.close()
                raise
            self._store = store
        return self._manuals

    def _close_index(self) -> None:
        if self._store:
            self._store.close()
            self._store = self._manuals = None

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
