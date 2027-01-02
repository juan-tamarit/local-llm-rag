"""La biblioteca de documentos: listarla, cambiarla y procesar lo nuevo en segundo plano.

El estado no se guarda: sale de comparar los archivos con el índice, así que sigue siendo
cierto tras reiniciar. Los documentos, el índice y el estado se cambian solo en el hilo del
índice, así que no hacen falta cerrojos; el de procesado lee y trocea una copia y le pide cada
paso.
"""
import ctypes
import hashlib
import logging
import os
import shutil
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from threading import Thread

from src.api.document_names import (EXTENSIONS, MANUALS_FOLDER, DocumentError, check_name,
                                    is_link, is_managed, locate)
from src.index_access import IndexUnavailableError
from src.ingestion.base import document_id_from_source
from src.ingestion.factory import build_default_pipeline
from src.model_paths import EMBEDDING_MODEL, ROOT
from src.sync import find_documents, index_version, is_current, is_partial, split_document

logger = logging.getLogger(__name__)

DEFAULT_DOCS_DIR = ROOT / "data" / "documents"
UPLOAD_PREFIX, UPLOAD_SUFFIX = ".subida-", ".parcial"  # sin lector: la ingesta no lo ve
# Lo que hace de una vez en el hilo del índice, y por tanto lo que puede esperar quien pregunta
# (además de que se rehaga la búsqueda por palabras cuando algo ha cambiado).
BATCH_SIZE = 8  # fragmentos que se vectorizan (0,3 s en CPU)
WRITE_BATCH = 64  # fragmentos que se guardan o se borran
NO_TEXT = "No tiene texto que indexar."
UNREADABLE = "No se ha podido leer: está dañado, protegido o no es del formato que dice su extensión."
NOT_OPENED = "No se puede abrir el archivo. Comprueba que ningún programa lo tiene bloqueado."
NOT_PROCESSED = "No se ha podido procesar. El detalle está en la consola del servidor."
NO_MODEL = ("No se puede cargar el modelo de embeddings (la primera vez hace falta conexión). Se "
            "reintenta al pedir la lista; el detalle está en la consola del servidor.")
GONE = ("El archivo ya no está en la biblioteca, pero sus fragmentos siguen en las búsquedas. "
        "Quítalo para borrarlos.")
GONE_UNREMOVABLE = ("El archivo ya no está en la biblioteca, pero sus fragmentos siguen en las "
                    "búsquedas. Para borrarlos, cierra el servidor y ejecuta scripts.ingest.")


class _Abandoned(BaseException):
    """No es `Exception` para que ningún lector la trate como un documento dañado."""


class Library:
    def __init__(self, root: Path, assistant):
        self.root = root
        self.assistant = assistant
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="documents")
        self._pending: dict[str, object] = {}  # documento -> encargo vigente
        self._processing: object | None = None
        self._model_error: str | None = None
        self._errors: dict[str, tuple[str, str]] = {}  # documento -> (huella, motivo)
        self._hashes: dict[str, tuple[tuple[int, int], str]] = {}
        self._version = index_version(EMBEDDING_MODEL)
        self._closing = False

    def start(self) -> None:
        """Retoma en segundo plano lo que quedó sin procesar."""
        self.assistant.submit(self._resume)

    def close(self) -> None:
        # En el hilo del índice: lo que venga detrás ya no encola nada.
        self.assistant.on_index(self._stop)
        self._worker.shutdown(cancel_futures=True)

    def documents(self) -> list[dict]:
        return self.assistant.on_index(self._list)

    def check_upload(self, name: str, replace: bool) -> None:
        """Rechaza antes de recibir el documento lo que no se va a guardar."""
        self.assistant.on_index(self._target, name, replace)

    def new_upload(self):
        """Archivo donde recibir un documento; quien lo pide lo borra si no lo entrega."""
        self.root.mkdir(parents=True, exist_ok=True)
        return tempfile.NamedTemporaryFile(
            dir=self.root, prefix=UPLOAD_PREFIX, suffix=UPLOAD_SUFFIX, delete=False)

    def add(self, name: str, upload: Path, replace: bool) -> None:
        """Pone en su sitio, de una vez, un documento ya recibido entero y lo encola."""
        self.assistant.on_index(self._add, name, upload, replace)

    def remove(self, name: str) -> None:
        self.assistant.on_index(self._remove, name)

    # Desde aquí, en el hilo de procesado corren `_process`, `_unless_stale`, `_clear`, `_discard`,
    # `_publish` y `_give_up`; todo lo demás, en el del índice (`_stale`, que solo lee, en los
    # dos). Las de procesado no se pueden llamar desde el del índice: al pedirle un paso, o al
    # esperar la lectura, se quedaría esperándose a sí mismo.

    def _stop(self) -> None:
        self._closing = True  # el documento en marcha se deja a medias: se corta su lectura o entre dos tandas

    def _resume(self) -> None:
        try:
            for leftover in self.root.glob(f"{UPLOAD_PREFIX}*{UPLOAD_SUFFIX}"):
                with suppress(OSError):  # abierto en otro programa: se queda para otra vez
                    leftover.unlink()
            if self._files()[0]:
                self._list()
                if not self._pending:  # sin nada que hacer, el índice queda libre para la terminal
                    self.assistant.close_unused_index()
        except (IndexUnavailableError, OSError) as exc:
            logger.warning("No se han podido revisar los documentos: %s", exc)

    def _files(self):
        if not self.root.is_dir():
            return {}, []
        return find_documents(self.root, EXTENSIONS)

    def _list(self) -> list[dict]:
        files, unreadable = self._files()
        stats = _stats(files.values())
        indexed = {d["source"]: d for d in self.assistant.indexed_documents().values()}
        linked = {folder for folder in {path.parent for path in files.values()}
                  if is_link(self.root, folder)}
        found = []
        for name, path in files.items():
            entry = self._describe(name, path, stats.get(path), indexed.get(name))
            if path.parent in linked:  # lo de una carpeta enlazada no se toca
                entry["modificable"] = False
            found.append(entry)
        hidden = tuple("" if folder == "." else f"{folder}/" for folder, _ in unreadable)
        for name, document in indexed.items():
            if name in files or name.startswith(hidden):
                continue
            if not is_partial(document):
                reason = GONE if _is_accepted(name) else GONE_UNREMOVABLE
                found.append(self._entry(name, "error", None, document, reason))
            elif name not in self._pending:  # un borrado que se quedó a medias: se termina
                self._queue(name, self._discard)
        return sorted(found, key=lambda entry: entry["archivo"])

    def _describe(self, name: str, path: Path, stat: os.stat_result | None,
                  document: dict | None) -> dict:
        """El estado de un documento; si no está al día ni ha fallado, lo encola."""
        size = stat.st_size if stat else None
        if name in self._pending:
            running = self._pending[name] is self._processing
            return self._entry(name, "procesando" if running else "pendiente", size, document,
                               self._model_error)
        try:
            if not stat:
                raise FileNotFoundError(path)
            digest = self._hash(name, path, stat)
        except OSError:
            return self._entry(name, "error", size, document, NOT_OPENED)
        if is_current(document, {"content_hash": digest, "index_version": self._version}):
            return self._entry(name, "listo", size, document)
        failed_digest, reason = self._errors.get(name, (None, None))
        if failed_digest == digest:
            return self._entry(name, "error", size, document, reason)
        self._queue(name)
        return self._entry(name, "pendiente", size, document, self._model_error)

    def _entry(self, name: str, state: str, size: int | None, document: dict | None,
               reason: str | None = None) -> dict:
        return {"archivo": name, "estado": state, "bytes": size,
                "fragmentos": document["chunks"] if document and not is_partial(document) else 0,
                "motivo": reason,
                # Un manual cuyo archivo ya no está sí se puede quitar del índice.
                "modificable": _is_accepted(name) and (size is None or not is_managed(self.root, name))}

    def _hash(self, name: str, path: Path, stat: os.stat_result) -> str:
        seen = (stat.st_mtime_ns, stat.st_size)
        if self._hashes.get(name, (None,))[0] != seen:
            self._hashes[name] = seen, hashlib.sha256(path.read_bytes()).hexdigest()
        return self._hashes[name][1]

    def _target(self, name: str, replace: bool) -> Path:
        path = locate(self.root, name)
        if is_managed(self.root, name):
            raise DocumentError(403, _managed_message())
        if path.is_dir():
            raise DocumentError(409, f"«{name}» es una carpeta.")
        if path.exists() and not replace:
            raise DocumentError(409, f"Ya existe «{name}». Para sustituirlo, añade ?sustituir=true.")
        return path

    def _add(self, name: str, upload: Path, replace: bool) -> None:
        target = self._target(name, replace)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(upload, target)
        except (FileExistsError, NotADirectoryError):
            raise DocumentError(409, f"No se puede crear la carpeta de «{name}»: hay un archivo "
                                     "con ese nombre.") from None
        except PermissionError:
            raise DocumentError(409, f"«{name}» está abierto en otro programa. Ciérralo y "
                                     "vuelve a subirlo.") from None
        self._hashes.pop(name, None)
        self._queue(name)

    def _remove(self, name: str) -> None:
        document_id = document_id_from_source(name)
        try:
            path = locate(self.root, name)
        except DocumentError as exc:
            if exc.status != 409:
                raise
            path = None  # en el disco se escribe distinto: ese archivo no es este documento
        document = self.assistant.indexed_documents().get(document_id)
        if path and path.exists():
            if is_managed(self.root, name):
                raise DocumentError(403, _managed_message())
            if not path.is_file():
                raise DocumentError(404, "No existe ese documento.")
        elif not document or is_partial(document):  # a medias y sin archivo: ya se está quitando
            raise DocumentError(404, "No existe ese documento.")
        self._pending.pop(name, None)
        self._errors.pop(name, None)
        # Primero el índice: un corte deja el archivo, que se vuelve a indexar, o un documento a
        # medias, que no se busca. La primera tanda ahora y el resto, en segundo plano.
        try:
            points = self.assistant.start_change(document_id)
            if points:
                self.assistant.delete_points(document_id, points[:WRITE_BATCH])
        except Exception:
            if path:
                self._queue(name)  # como con el archivo abierto: que no se quede oculto
            raise
        try:
            if path:
                path.unlink(missing_ok=True)
        except PermissionError:
            self._queue(name)  # sigue en la biblioteca: que no se quede fuera de las búsquedas
            raise DocumentError(409, f"«{name}» está abierto en otro programa. Ciérralo y "
                                     "vuelve a quitarlo.") from None
        if points[WRITE_BATCH:]:
            self._queue(name, self._discard)

    def _queue(self, name: str, work=None) -> None:
        job = self._pending[name] = object()
        self._errors.pop(name, None)
        if not self._closing:
            self._worker.submit(work or self._process, name, job)

    def _stale(self, name: str, job: object) -> bool:
        """Si el encargo ya no vale: se ha quitado o sustituido, o el servidor se cierra."""
        return self._closing or self._pending.get(name) is not job

    def _take_copy(self, name: str, job: object, folder: Path) -> Path | None:
        """Copia el documento para leerlo sin tener abierto el original, que se puede cambiar."""
        if self._stale(name, job):
            return None
        self._processing = job
        copy = folder / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(self.root / name, copy)
        except (FileNotFoundError, PermissionError):  # ya no está o no deja leerse: no es un error
            del self._pending[name]
            return None
        return copy

    def _process(self, name: str, job: object) -> None:
        on_index = self.assistant.on_index
        digest = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                copy = on_index(self._take_copy, name, job, Path(folder))
                if not copy:
                    return
                digest = hashlib.sha256(copy.read_bytes()).hexdigest()
                try:
                    chunks = self._unless_stale(name, job, lambda: split_document(
                        build_default_pipeline(base_dir=folder), copy))
                except Exception as exc:
                    # Ya como texto: guardar la excepción dejaría abierto el archivo.
                    logger.warning("No se ha podido leer %s: %s", name, repr(exc))
                    self._give_up(name, job, digest, UNREADABLE)
                    return
            if chunks is None:
                return
            if chunks:
                try:
                    on_index(self._load_model)
                except Exception as exc:  # el modelo no carga: tampoco es culpa del documento
                    logger.warning("%s sigue pendiente: %r", name, exc)
                    on_index(self._forget, name, job)
                    return
            vectors = []
            for start in range(0, len(chunks), BATCH_SIZE):
                if self._stale(name, job):
                    return
                texts = [chunk.content for chunk in chunks[start:start + BATCH_SIZE]]
                vectors += on_index(self.assistant.embed, texts)
            self._publish(name, job, digest, chunks, vectors)
        except IndexUnavailableError as exc:  # no es culpa del documento: se reintentará
            logger.warning("%s sigue pendiente: %s", name, exc)
            on_index(self._forget, name, job)
        except Exception:
            logger.exception("Fallo al procesar %s", name)
            digest = digest or self._hashes.get(name, (None, None))[1]
            self._give_up(name, job, digest, NOT_PROCESSED)

    def _unless_stale(self, name: str, job: object, work):
        """El resultado de `work`, o None si el encargo deja de valer y se corta a medias."""
        result = Future()

        def run() -> None:
            try:
                result.set_result(work())
            except BaseException as exc:
                result.set_exception(exc)

        # Leer y trocear un documento grande lleva minutos: va en un hilo al que se le lanza
        # una excepción para que ni la cola ni el cierre lo esperen. Abandonarlo sin más
        # dejaba colgado el proceso al salir con torch cargado.
        thread = Thread(target=run)
        thread.start()
        thread.join(0.1)
        while thread.is_alive():
            if self._stale(name, job):
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(thread.ident), ctypes.py_object(_Abandoned))
                thread.join(1)  # si alguien se la traga, se vuelve a lanzar
            else:
                thread.join(0.1)
        try:
            return None if self._stale(name, job) else result.result()
        finally:
            # La excepción guardada y `result` se apuntan entre sí y retienen los marcos de la
            # lectura, con el archivo abierto: Windows no dejaría borrar la copia temporal.
            del result

    def _load_model(self) -> None:
        try:
            self.assistant.load_manuals()
        except Exception:
            self._model_error = NO_MODEL
            raise
        self._model_error = None

    def _step(self, name: str, job: object, task, *args) -> bool:
        """Un paso corto en el hilo del índice, si el encargo sigue vigente."""
        if self._stale(name, job):
            return False
        task(*args)
        return True

    def _clear(self, name: str, job: object) -> bool:
        """Borra por tandas lo indexado de un documento; False si el encargo deja de valer."""
        on_index = self.assistant.on_index
        document_id = document_id_from_source(name)
        points = []
        if not on_index(self._step, name, job,
                        lambda: points.extend(self.assistant.start_change(document_id))):
            return False
        return all(on_index(self._step, name, job, self.assistant.delete_points, document_id,
                            points[start:start + WRITE_BATCH])
                   for start in range(0, len(points), WRITE_BATCH))

    def _discard(self, name: str, job: object) -> None:
        """Termina de quitar del índice un documento cuyo archivo ya no está."""
        try:
            self._clear(name, job)
        finally:
            self.assistant.on_index(self._forget, name, job)

    def _publish(self, name: str, job: object, digest: str, chunks: list, vectors: list) -> None:
        """Cambia por tandas la versión indexada; hasta la última, el documento no se busca."""
        if not self._clear(name, job):
            return
        on_index = self.assistant.on_index
        document_id = document_id_from_source(name)
        payload = {"content_hash": digest, "index_version": self._version,
                   "document_chunks": len(chunks)}
        for start in range(0, len(chunks), WRITE_BATCH):
            end = start + WRITE_BATCH
            if not on_index(self._step, name, job, self.assistant.add_chunks, document_id,
                            chunks[start:end], vectors[start:end], payload):
                return
        if chunks:
            on_index(self._step, name, job, self._pending.pop, name)
        else:
            on_index(self._step, name, job, self._fail, name, digest, NO_TEXT)

    def _give_up(self, name: str, job: object, digest: str | None, reason: str) -> None:
        # Como en la ingesta: la versión anterior se conserva, pero no un documento a medias.
        document_id = document_id_from_source(name)
        try:
            if is_partial(self.assistant.on_index(self.assistant.indexed_documents).get(document_id)):
                self._clear(name, job)
        except Exception:  # se queda a medias, que no se busca
            logger.exception("No se ha podido borrar lo que quedó a medias de %s", name)
        self.assistant.on_index(self._step, name, job, self._fail, name, digest, reason)

    def _fail(self, name: str, digest: str | None, reason: str) -> None:
        del self._pending[name]
        self._errors[name] = digest, reason

    def _forget(self, name: str, job: object) -> None:
        if not self._stale(name, job):
            del self._pending[name]


def _is_accepted(name: str) -> bool:
    """Si la API admite ese nombre; lo copiado a mano puede no cumplirlo."""
    try:
        check_name(name)
    except DocumentError:
        return False
    return True


def _stats(paths) -> dict[Path, os.stat_result]:
    """De cada carpeta de una vez: en Windows, un `stat` por archivo cuesta mucho más."""
    found = {}
    for folder in {path.parent for path in paths}:
        with suppress(OSError), os.scandir(folder) as entries:
            for entry in entries:
                with suppress(OSError):
                    found[Path(entry.path)] = entry.stat()
    return found


def _managed_message() -> str:
    return (f"`{MANUALS_FOLDER}/` y las carpetas de manuales descargados las gestiona la descarga "
            "de manuales: no se suben ni se quitan archivos sueltos.")
