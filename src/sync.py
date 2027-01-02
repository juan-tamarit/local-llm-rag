"""Pone el índice al día con la carpeta de documentos procesando solo las diferencias.

Cada fragmento guarda la huella de su archivo, la versión del troceado y cuántos fragmentos
tiene su documento. Si algo no coincide (cambio, corte a medias o índice antiguo), el
documento se vuelve a procesar. Quien mantenga un BM25Index en memoria debe llamar a
refresh() después.
"""
import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from src.embeddings.embedder import MAX_SEQ_LENGTH
from src.embeddings.vector_store import VectorStore
from src.ingestion.base import document_id_from_source
from src.ingestion.factory import build_default_pipeline
from src.ingestion.pipeline import IngestionPipeline
from src.processing.code_splitter import CODE_EXTENSIONS, CodeSplitter
from src.project import ENVIRONMENT_MARKS, IGNORED_DIRS
from src.processing.text_splitter import RecursiveTextSplitter

logger = logging.getLogger(__name__)

OFFICE_LOCK_PREFIX = "~$"  # lo que Office deja junto a un documento abierto


class WouldEmptyIndexError(Exception):
    """La carpeta falta, está vacía o es otra: seguir borraría del índice todo lo que tenía."""


@dataclass
class SyncReport:
    """Qué ha pasado con cada documento, identificado por su ruta relativa."""

    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    empty: List[str] = field(default_factory=list)  # sin texto que indexar
    failed: List[Tuple[str, str]] = field(default_factory=list)  # (ruta, motivo)
    chunks: int = 0
    truncated: int = 0
    embed_seconds: float = 0.0


def index_version(model_name: str) -> str:
    """Cambia cuando cambia el modelo o el código que lee, trocea o embebe los documentos."""
    src = Path(__file__).parent
    code = [*src.glob("ingestion/*.py"), *src.glob("processing/*.py"), src / "embeddings" / "embedder.py"]
    digest = hashlib.sha256(model_name.encode())
    for path in sorted(code):
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:16]


def find_documents(root: Path, extensions) -> Tuple[Dict[str, Path], List[Tuple[str, str]]]:
    """Documentos con lector (por ruta relativa) y carpetas que no se han podido recorrer."""
    files: Dict[str, Path] = {}
    unreadable: List[Tuple[str, str]] = []

    def on_error(error: OSError) -> None:
        unreadable.append((Path(error.filename).relative_to(root).as_posix(), str(error)))

    for folder, dirs, names in os.walk(root, onerror=on_error):
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".") and d not in IGNORED_DIRS
            and not any(os.path.exists(os.path.join(folder, d, mark)) for mark in ENVIRONMENT_MARKS)
        ]
        for name in names:
            path = Path(folder, name)
            if path.suffix.lower() in extensions and not name.startswith(OFFICE_LOCK_PREFIX):
                files[path.relative_to(root).as_posix()] = path
    return dict(sorted(files.items())), unreadable


def is_partial(document: Optional[dict]) -> bool:
    """Un corte deja menos fragmentos de los anotados; los índices antiguos no anotan nada."""
    return document is not None and document["document_chunks"] not in (None, document["chunks"])


def is_current(document: Optional[dict], stamp: dict) -> bool:
    """Si lo indexado (una entrada de `list_documents`) es este archivo con este código."""
    return (document is not None and not is_partial(document)
            and all(document[key] == value for key, value in stamp.items()))


def split_document(pipeline: IngestionPipeline, path: Path) -> list:
    """Lee un documento y lo trocea como corresponde a su tipo."""
    splitter = CodeSplitter() if path.suffix.lower() in CODE_EXTENSIONS else RecursiveTextSplitter()
    return splitter.chunk(pipeline.ingest_file(path))


def sync_library(
    docs_dir: Union[str, Path], store: VectorStore, embedder, prune: bool = False
) -> SyncReport:
    """Indexa lo nuevo y lo cambiado de `docs_dir` y borra del índice lo que ya no está.

    Con `prune` se admite que la carpeta falte, esté vacía o no comparta ningún documento con
    el índice, y se borra todo lo que este tenía.

    Raises:
        WouldEmptyIndexError: en esos casos, si no se ha pedido `prune`.
    """
    root = Path(docs_dir).resolve()
    pipeline = build_default_pipeline(base_dir=root)
    files, unreadable_dirs = find_documents(root, pipeline.readers) if root.is_dir() else ({}, [])
    if not files and not prune:
        raise WouldEmptyIndexError(f"No existe o no tiene documentos admitidos: {root}")

    version = index_version(embedder.model_name)
    indexed = store.list_documents()
    if indexed and not prune and indexed.keys().isdisjoint(map(document_id_from_source, files)):
        raise WouldEmptyIndexError(f"Ningún documento del índice está en {root}. ¿Es otra carpeta?")
    report = SyncReport(failed=list(unreadable_dirs))

    # Antes de procesar: si un corte dejara solo documentos que ya no están, la siguiente
    # ejecución creería que es otra carpeta.
    missing = indexed.keys() - set(map(document_id_from_source, files))
    hidden = tuple("" if folder == "." else f"{folder}/" for folder, _ in unreadable_dirs)  # "." es la raíz
    for document_id in sorted(missing, key=lambda id_: indexed[id_]["source"]):
        source = indexed[document_id]["source"]
        if not source.startswith(hidden):
            store.delete_by_document(document_id)
            report.removed.append(source)

    for source, path in files.items():
        document_id = document_id_from_source(source)
        previous = indexed.get(document_id)
        try:
            stamp = {"content_hash": hashlib.sha256(path.read_bytes()).hexdigest(), "index_version": version}
            if is_current(previous, stamp):
                report.unchanged.append(source)
                continue
            chunks = split_document(pipeline, path)
        except Exception as exc:
            report.failed.append((source, str(exc)))
            if is_partial(previous):
                store.delete_by_document(document_id)
            continue

        if chunks:
            texts = [c.content for c in chunks]
            report.truncated += sum(embedder.count_tokens(t) > MAX_SEQ_LENGTH for t in texts)
            start = time.perf_counter()
            vectors = embedder.embed_passages(texts)
            report.embed_seconds += time.perf_counter() - start
        if previous:
            store.delete_by_document(document_id)
        if not chunks:
            report.empty.append(source)
            continue
        store.add_chunks(chunks, vectors, {**stamp, "document_chunks": len(chunks)})
        report.chunks += len(chunks)
        (report.updated if previous else report.added).append(source)
        logger.info("%s -> %d chunks", source, len(chunks))

    return report
