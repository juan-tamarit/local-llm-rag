"""Consultar y cambiar el modelo de este ordenador, desde cualquier cliente."""
from __future__ import annotations

from dataclasses import dataclass

from src import model_paths
from src.generation import ollama


@dataclass(frozen=True)
class InstalledModel:
    name: str
    size: int                                # bytes
    capabilities: tuple[str, ...] = ()       # solo lo informa Ollama


def installed_models(engine: str) -> list[InstalledModel]:
    """Los modelos ya descargados que pueden generar respuestas con ese motor."""
    if engine == "ollama":
        return [model for model in _ollama_models() if _generates(model)]
    if not model_paths.MODELS_DIR.is_dir():
        return []
    models = []
    for folder in sorted(model_paths.MODELS_DIR.iterdir()):
        name = folder.name.replace("--", "/", 1)
        complete = (folder / "config.json").is_file() and not name.endswith(".parcial")
        if complete and name != model_paths.EMBEDDING_MODEL:
            size = sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
            models.append(InstalledModel(name, size))
    return models


def set_model(name: str, engine: str | None = None,
              on_progress: model_paths.ProgressCallback = lambda *progress: None) -> None:
    """Cambia el modelo (y el motor, si se indica), descargándolo antes si falta.

    Si algo falla, lanza RuntimeError o ValueError y la configuración queda como estaba.
    """
    name = name.strip()
    if not name:
        raise ValueError("Indica el nombre del modelo.")
    changes = {"generador": name}
    if engine:
        changes["motor"] = engine
    if engine not in (None, *model_paths.ENGINES):
        raise ValueError(f"Motor desconocido: '{engine}'.")
    model_paths.model_settings()  # una configuración mal escrita se avisa antes de descargar
    if (engine or model_paths.generator_engine()) == "ollama":
        _ensure_in_ollama(name, on_progress)
    else:
        model_paths.local_model_path(name, on_progress)
    model_paths.save_local_settings(changes)


def _ensure_in_ollama(name: str, on_progress: model_paths.ProgressCallback) -> None:
    model = _find(name)
    if model is None:
        ollama.pull_model(name, on_progress)
        model = _find(name)
    if model and not _generates(model):
        raise ValueError(f"'{name}' no genera texto: es, por ejemplo, un modelo de embeddings.")


def _find(name: str) -> InstalledModel | None:
    # Sin etiqueta, Ollama entiende ":latest".
    full_name = name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
    return next((m for m in _ollama_models() if m.name in (name, full_name)), None)


def _ollama_models() -> list[InstalledModel]:
    return [InstalledModel(m["name"], m["size"], tuple(m.get("capabilities", ())))
            for m in ollama.list_models()]


def _generates(model: InstalledModel) -> bool:
    # Las versiones de Ollama que no informan de las capacidades se dan por buenas.
    return not model.capabilities or "completion" in model.capabilities
