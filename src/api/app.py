"""Sirve el asistente en este ordenador: preguntas, documentos, dependencias y estado por HTTP.

    uv run servir
"""
import argparse
import asyncio
import json
import logging
import traceback
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Thread
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import (AfterValidator, BaseModel, ConfigDict, Field, StringConstraints,
                      field_validator, model_validator)
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from src.api import library, service
from src.api.document_names import DocumentError
from src.asking import MODES
from src.dependencies_cli import gather
from src.generation.base import Cancellation, Exchange
from src.index_access import DEFAULT_INDEX_DIR, IndexUnavailableError
from src.project import ProjectRetriever, UnreadableFile

logger = logging.getLogger(__name__)

HOST = "127.0.0.1"
LOCAL_NAMES = {HOST, "localhost"}
UNEXPECTED = "Error inesperado. El detalle está en la consola del servidor."
NO_MEMORY = "La gráfica se ha quedado sin memoria. Elige un modelo más pequeño."
CLOSING = "El servidor se ha cerrado: la respuesta está incompleta."
MAX_BODY_BYTES = 2_000_000
MAX_DOCUMENT_BYTES = 50_000_000
DOCUMENTS = "/api/documentos"
TOO_BIG = f"El documento es demasiado grande (máximo {MAX_DOCUMENT_BYTES // 1_000_000} MB)."
EMPTY_UPLOAD = "El documento está vacío: no se ha guardado nada."
CUT_UPLOAD = "La subida se ha cortado: no se ha guardado nada."
REFUSALS = {404: "No existe esa dirección.", 405: "Esa dirección no admite ese método.",
            413: "La petición es demasiado grande."}


def _absolute(folder: str) -> str:
    # Una ruta relativa se resolvería desde la carpeta del servidor, que quien llama no ve.
    if not Path(folder).is_absolute():
        raise ValueError("`proyecto` debe ser la ruta completa de la carpeta.")
    return folder


Folder = Annotated[str, AfterValidator(_absolute)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")  # un nombre mal escrito no se ignora


class Turn(_Model):
    pregunta: str
    respuesta: str


class Question(_Model):
    pregunta: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100_000)]
    modo: Literal["consultor", "programador"] = "consultor"
    proyecto: Folder | None = None
    archivo: str | None = Field(None, min_length=1)
    historial: list[Turn] = []

    @field_validator("pregunta")
    @classmethod
    def not_empty(cls, question: str) -> str:
        if not question:
            raise ValueError("La pregunta está vacía.")
        return question

    @model_validator(mode="after")
    def file_needs_project(self):
        if self.archivo and self.proyecto is None:
            raise ValueError("Para preguntar por un `archivo`, indica también `proyecto`.")
        return self

    def retriever(self) -> ProjectRetriever | None:
        """El proyecto preguntado, con las mismas reglas de lectura que la terminal."""
        if self.proyecto is None:
            return None
        root = Path(self.proyecto)
        return ProjectRetriever(root, root / self.archivo if self.archivo else None)


class DependenciesQuery(_Model):
    proyecto: Folder
    archivo: str = Field(min_length=1)
    profundidad: int | None = None

    @field_validator("profundidad")
    @classmethod
    def at_least_one(cls, depth: int | None) -> int | None:
        if depth is not None and depth < 1:
            raise ValueError("`profundidad` debe ser 1 o más.")
        return depth


def _dependencies(query: DependenciesQuery) -> dict:
    root = Path(query.proyecto).resolve()
    # Unida a la carpeta: si no está ahí, no se busca en la del servidor.
    report = gather(root, root / query.archivo, query.profundidad)
    return {"archivo": report.file,
            "depende_de": _levels(report.dependencies),
            "dependen_de_el": _levels(report.dependents),
            "externas": report.direct.external,
            "sin_resolver": report.direct.unresolved,
            "dudosas": report.direct.ambiguous,
            "no_se_leen": report.direct.unread,
            "avisos": report.notices}


def _levels(files: list[tuple[str, int]]) -> list[dict]:
    return [{"archivo": path, "distancia": level} for path, level in files]


async def _receive(request: Request, documents: library.Library, name: str, replace: bool) -> None:
    """Guarda el cuerpo según llega y solo lo entrega a la biblioteca si está entero."""
    upload = await run_in_threadpool(documents.new_upload)
    path = Path(upload.name)
    try:
        size = 0
        with upload:
            async for piece in request.stream():
                size += len(piece)  # lo anunciado en Content-Length no basta
                if size > MAX_DOCUMENT_BYTES:
                    raise DocumentError(413, TOO_BIG)
                upload.write(piece)
        if not size:  # sustituiría un documento por nada, por un fallo de quien lo envía
            raise DocumentError(400, EMPTY_UPLOAD)
        await run_in_threadpool(documents.add, name, path, replace)
    except ClientDisconnect:
        raise DocumentError(400, CUT_UPLOAD) from None
    finally:
        path.unlink(missing_ok=True)


def create_app(index_dir: Path = DEFAULT_INDEX_DIR, docs_dir: Path | None = None) -> FastAPI:
    assistant = service.Assistant(index_dir)
    documents = library.Library(docs_dir or library.DEFAULT_DOCS_DIR, assistant)

    @asynccontextmanager
    async def lifespan(app):
        documents.start()
        yield
        documents.close()
        assistant.close()

    # Sin las páginas de documentación: cargan archivos de internet.
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(_LocalOnly)
    app.state.assistant, app.state.library = assistant, documents

    # `def` y no `async def`: leer el proyecto y buscar bloquean, y así van fuera del bucle.
    @app.get("/api/estado")
    def state():
        return service.state()

    @app.post("/api/fragmentos")
    def fragments(body: Question):
        return assistant.fragments(body.pregunta, body.retriever())

    @app.post("/api/dependencias")
    def dependencies(body: DependenciesQuery):
        return _dependencies(body)

    @app.post("/api/preguntar")
    def ask(body: Question):
        project = body.retriever()  # una carpeta o un archivo que no valen, antes de empezar
        history = [Exchange(t.pregunta, t.respuesta) for t in body.historial]
        return _EventStream(lambda emit, cancel: assistant.answer(
            body.pregunta, MODES[body.modo], project, history, cancel, emit))

    @app.get(DOCUMENTS)
    def list_documents():
        return {"documentos": documents.documents()}

    @app.put(DOCUMENTS + "/{name:path}", status_code=202)
    async def upload_document(name: str, request: Request, sustituir: bool = False):
        await run_in_threadpool(documents.check_upload, name, sustituir)
        await _receive(request, documents, name, sustituir)
        return {"archivo": name, "estado": "pendiente"}

    @app.delete(DOCUMENTS + "/{name:path}")
    def remove_document(name: str):
        documents.remove(name)
        return {"archivo": name}

    app.add_exception_handler(DocumentError, lambda request, exc: _error(exc.status, str(exc)))
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _refused)
    for failure, status in ((ValueError, 400), (IndexUnavailableError, 503),
                            (RuntimeError, 503), (OSError, 503), (Exception, 500)):
        app.add_exception_handler(failure, _explain(status))
    return app


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status)


def _explain(status: int):
    def handler(request: Request, exc: Exception) -> JSONResponse:
        # Lo que dice el motor está escrito para quien pregunta; lo demás, no.
        if status == 500:  # uvicorn ya escribe el volcado
            return _error(status, UNEXPECTED)
        _log(exc)
        return _error(400 if isinstance(exc, UnreadableFile) else status, str(exc))

    return handler


def _log(exc: Exception) -> None:
    """Deja en la consola qué ha fallado y dónde, sin volcado."""
    where = traceback.extract_tb(exc.__traceback__)[-1]
    logger.warning("No se ha podido responder: %r (%s:%d)", exc, where.filename, where.lineno)


def _refused(request: Request, exc: HTTPException) -> JSONResponse:
    return _error(exc.status_code, REFUSALS.get(exc.status_code, "No se puede atender la petición."))


def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    error = exc.errors()[0]
    if error["type"] == "json_invalid":
        return _error(400, "El cuerpo de la petición no es un JSON válido.")
    if error["type"] == "value_error":
        return _error(400, error["msg"].removeprefix("Value error, "))
    field = ".".join(str(part) for part in error["loc"][1:]) or "cuerpo"
    if error["type"] == "string_too_long":
        limit = error["ctx"]["max_length"]
        return _error(400, f"El dato `{field}` es demasiado largo (máximo {limit} caracteres).")
    return _error(400, f"El dato `{field}` falta, sobra o no es válido.")


class _LocalOnly:
    """Solo atiende a programas de este ordenador y a sus propias páginas."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and (refusal := _refusal(
                scope["method"], scope["path"], Headers(scope=scope))):
            await _error(*refusal)(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def _refusal(method: str, path: str, headers: Headers) -> tuple[int, str] | None:
    # Sin Origin (una imagen, un `fetch` sin CORS), el navegador aún dice de dónde viene.
    if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return 403, "No se atienden peticiones de otras páginas."
    # Host: una web ajena cuyo nombre apunte aquí (DNS rebinding) trae el suyo.
    host = headers.get("host", "")
    if host.rsplit(":", 1)[0].lower() not in LOCAL_NAMES:
        return 403, "Este servidor solo atiende a 127.0.0.1 y localhost."
    if headers.get("origin", f"http://{host}") != f"http://{host}":
        return 403, "No se atienden peticiones de otras páginas."
    # Sin exigir JSON, una página ajena podría enviar un POST sin pedir permiso antes.
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    if method == "POST" and content_type != "application/json":
        return 415, "La petición debe ir como application/json."
    # No con el `max_body_size` de FastAPI, que responde en texto y en inglés.
    if "transfer-encoding" in headers:
        return 411, "La petición debe indicar su tamaño (Content-Length)."
    upload = method == "PUT" and path.startswith(DOCUMENTS + "/")
    if int(headers.get("content-length") or 0) > (MAX_DOCUMENT_BYTES if upload else MAX_BODY_BYTES):
        return 413, TOO_BIG if upload else REFUSALS[413]
    return None


def _frame(event: str, data: dict) -> bytes:
    text = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    return text.encode(errors="replace")


class _EventStream(Response):
    """Eventos SSE de un trabajo que bloquea, cancelado si quien pregunta se va."""

    media_type = "text/event-stream"

    def __init__(self, work):
        super().__init__(headers={"Cache-Control": "no-cache"})
        del self.headers["content-length"]  # no se sabe cuánto ocupará
        self.work = work

    async def __call__(self, scope, receive, send):
        loop = asyncio.get_running_loop()
        frames: asyncio.Queue = asyncio.Queue()
        cancel = Cancellation()

        def put(frame: bytes | None) -> None:
            with suppress(RuntimeError):  # el servidor ya se ha cerrado
                loop.call_soon_threadsafe(frames.put_nowait, frame)

        def emit(event: str, data: dict) -> None:
            put(_frame(event, data))

        async def forward():
            while frame := await frames.get():
                await send({"type": "http.response.body", "body": frame, "more_body": True})
            await send({"type": "http.response.body", "body": b""})

        async def hung_up():
            while (await receive())["type"] != "http.disconnect":
                pass

        await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
        # Un hilo por pregunta: una que espera su turno no ocupa los que atienden lo demás.
        Thread(target=self._run, args=(emit, cancel, put), daemon=True).start()
        tasks = [asyncio.create_task(forward()), asyncio.create_task(hung_up())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # uvicorn, al cerrarse: en vez de cortar, se dice que falta el resto.
            tasks[0].cancel()
            await send({"type": "http.response.body", "body": _frame("error", {"mensaje": CLOSING})})
        finally:
            cancel.cancel()
            for task in tasks:
                task.cancel()

    def _run(self, emit, cancel, put) -> None:
        try:
            self.work(emit, cancel)
        except (RuntimeError, ValueError, OSError) as exc:
            _log(exc)
            # torch describe la falta de memoria con un volcado en inglés.
            message = NO_MEMORY if type(exc).__name__ == "OutOfMemoryError" else str(exc)
            emit("error", {"mensaje": message})
        except Exception:
            logger.exception("Fallo al responder")
            emit("error", {"mensaje": UNEXPECTED})
        finally:
            put(None)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="servir", description=__doc__.splitlines()[0])
    parser.add_argument("--puerto", type=int, default=8000)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR,
                        help="carpeta del índice (por defecto, la del proyecto)")
    parser.add_argument("--documentos", type=Path,
                        help="carpeta de la biblioteca (por defecto, data/documents del proyecto)")
    args = parser.parse_args(argv)
    # Las respuestas a medias no pueden alargar el cierre con Ctrl+C.
    uvicorn.run(create_app(args.index_dir, args.documentos), host=HOST, port=args.puerto,
                timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
