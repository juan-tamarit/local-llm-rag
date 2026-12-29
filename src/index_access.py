"""Abrir el índice para consultarlo, explicando por qué no se puede cuando no se puede."""
from pathlib import Path

from src.embeddings.vector_store import VectorStore
from src.model_paths import ROOT

DEFAULT_INDEX_DIR = ROOT / "data" / "indexes" / "qdrant_db"


class IndexUnavailableError(RuntimeError):
    """El mensaje dice qué le pasa al índice y qué hacer."""


def open_index(index_dir: Path = DEFAULT_INDEX_DIR) -> VectorStore:
    """El índice abierto y con contenido; quien lo recibe debe cerrarlo."""
    how_to_index = (f"Copia tus documentos en {ROOT / 'data' / 'documents'} y, desde {ROOT}, "
                    "ejecuta: uv run python -m scripts.ingest")
    # Se comprueba antes porque VectorStore crea el índice que no encuentra.
    if not (index_dir / "meta.json").is_file():
        raise IndexUnavailableError(f"No hay índice en {index_dir}. {how_to_index}")
    try:
        store = VectorStore(persist_dir=str(index_dir))
    except RuntimeError as exc:
        if "already accessed" not in str(exc):
            raise
        raise IndexUnavailableError(
            "Otro proceso está usando el índice (otra pregunta o una actualización). "
            "Espera a que termine, o ciérralo, y vuelve a intentarlo."
        ) from exc
    if not store.count():
        store.close()
        raise IndexUnavailableError(f"El índice de {index_dir} está vacío. {how_to_index}")
    return store
