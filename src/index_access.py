"""Abrir el índice para consultarlo, explicando por qué no se puede cuando no se puede."""
import sqlite3
from pathlib import Path

from src.embeddings.vector_store import VectorStore
from src.model_paths import ROOT

DEFAULT_INDEX_DIR = ROOT / "data" / "indexes" / "qdrant_db"


class IndexUnavailableError(RuntimeError):
    """El mensaje dice qué le pasa al índice y qué hacer."""


class NoManualsError(IndexUnavailableError):
    """No hay índice o está vacío: todavía no se ha indexado nada."""


def _how_to_index(index_dir: Path) -> str:
    how = (f"Copia tus documentos en {ROOT / 'data' / 'documents'} y, desde {ROOT}, "
           "ejecuta: uv run python -m scripts.ingest")
    if index_dir != DEFAULT_INDEX_DIR:
        how += f' --index-dir "{index_dir.resolve()}"'
    return how


def empty_index_error(index_dir: Path) -> NoManualsError:
    return NoManualsError(f"El índice de {index_dir} está vacío. {_how_to_index(index_dir)}")


def open_index(index_dir: Path = DEFAULT_INDEX_DIR) -> VectorStore:
    """El índice abierto y con contenido; quien lo recibe debe cerrarlo."""
    how_to_index = _how_to_index(index_dir)
    # Se comprueba antes porque VectorStore crea el índice que no encuentra.
    if not (index_dir / "meta.json").is_file():
        raise NoManualsError(f"No hay índice en {index_dir}. {how_to_index}")
    try:
        store = VectorStore(persist_dir=str(index_dir))
        try:
            chunks = store.count()
        except BaseException:
            store.close()
            raise
    except Exception as exc:
        if isinstance(exc, RuntimeError) and "already accessed" in str(exc):
            raise IndexUnavailableError(
                "Otro proceso está usando el índice (otra pregunta o una actualización). "
                "Espera a que termine, o ciérralo, y vuelve a intentarlo."
            ) from exc
        # El índice puede estar bien: aquí no se aconseja borrarlo.
        if isinstance(exc, (OSError, MemoryError, sqlite3.OperationalError)):
            raise IndexUnavailableError(
                f"No se puede leer el índice de {index_dir}. Comprueba que tienes permiso sobre esa "
                "carpeta, que queda espacio en el disco y memoria libre, y que no la usa otro "
                f"programa, y vuelve a intentarlo.\nDetalle: {exc!r}"
            ) from exc
        # Un índice dañado falla de muchas formas (sqlite, pickle, JSON): se explican igual.
        raise IndexUnavailableError(
            f"No se puede abrir el índice de {index_dir}: está dañado o se creó con otro modelo. "
            f"Borra esa carpeta y vuelve a indexar. {how_to_index}\nDetalle: {exc!r}"
        ) from exc
    if not chunks:
        store.close()
        raise empty_index_error(index_dir)
    return store
