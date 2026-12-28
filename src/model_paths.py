"""Qué modelo se usa y dónde está: dentro del repo, en models/, descargándolo si falta."""
import shutil
import tomllib
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
IGNORED_FILES = ["*.onnx", "onnx/*", "openvino/*", "*.msgpack", "*.h5", "*.ot"]


def generator_model() -> str:
    """Modelo generador elegido: config.local.toml manda sobre config.toml."""
    for filename in ("config.local.toml", "config.toml"):
        path = ROOT / filename
        if not path.is_file():
            continue
        try:
            config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{filename} no se puede leer (guárdalo en UTF-8): {exc}") from exc
        if "generador" in config:
            raise ValueError(f"{filename}: `generador` debe ir debajo de una línea [modelos].")
        model_name = config.get("modelos", {}).get("generador")
        if model_name:
            return model_name
    raise ValueError("Falta el modelo: indica `generador` en la sección [modelos] de config.toml.")


def local_model_path(model_name: str) -> str:
    """Devuelve la carpeta del modelo ("org/modelo" -> models/org--modelo) y lo descarga si falta."""
    path = MODELS_DIR / model_name.replace("/", "--")
    if not (path / "config.json").is_file():
        _download(model_name, path)
    return str(path)


def _download(model_name: str, path: Path) -> None:
    # Se descarga en una carpeta provisional: la definitiva solo existe si la descarga se completó.
    partial = path.with_name(path.name + ".parcial")
    print(f"Descargando {model_name} en models/ (solo la primera vez)...")
    try:
        # Sin conexión, snapshot_download puede dar por buena una carpeta incompleta;
        # repo_info falla antes.
        revision = HfApi().repo_info(model_name).sha
        snapshot_download(
            model_name, revision=revision, local_dir=partial, ignore_patterns=IGNORED_FILES
        )
        # La caché de la descarga puede guardar trozos de intentos cortados.
        shutil.rmtree(partial / ".cache", ignore_errors=True)
        if path.is_dir():  # sin config.json: resto incompleto de una descarga antigua
            shutil.rmtree(path)
        partial.rename(path)
    except Exception as exc:
        raise RuntimeError(
            f"No se pudo descargar el modelo '{model_name}'. "
            f"Comprueba el nombre y la conexión y vuelve a intentarlo. Detalle: {exc}"
        ) from exc
