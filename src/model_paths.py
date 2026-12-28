"""Rutas locales de los modelos descargados con scripts/download_models.py."""
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def local_model_path(model_name: str) -> str:
    """Devuelve la carpeta local del modelo ("org/modelo" -> models/org--modelo)."""
    path = MODELS_DIR / model_name.replace("/", "--")
    # Se busca config.json y no solo la carpeta: una descarga interrumpida deja la carpeta creada.
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"El modelo '{model_name}' no está descargado en {path}. "
            "Descárgalo con: uv run python -m scripts.download_models"
        )
    return str(path)
