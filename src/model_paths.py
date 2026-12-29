"""Qué modelo se usa y dónde está: dentro del repo, en models/, descargándolo si falta."""
import json
import os
import re
import shutil
import tomllib
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
IGNORED_FILES = ["*.onnx", "onnx/*", "openvino/*", "*.msgpack", "*.h5", "*.ot"]


EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
# Lo que Transformers sabe cargar; un repositorio que solo traiga GGUF u otro formato no vale.
WEIGHT_FILES = ("model*.safetensors", "pytorch_model*.bin")

ENGINES = ("ollama", "transformers")
# Ajustes admitidos en [modelos] y su tipo.
SETTINGS = {"motor": str, "generador": str, "contexto": int, "respuesta": int}
MISMATCH_HINT = (
    "Revisa que `motor` y `generador` correspondan: con Ollama el nombre es como "
    '"qwen3.5:4b" y con Transformers, "organización/modelo" de Hugging Face. '
    "Para pasar de uno a otro hay que cambiar los dos ajustes."
)

# (estado, bytes descargados, bytes totales); los dos últimos, None si no se conocen.
ProgressCallback = Callable[[str, int | None, int | None], None]


def generator_engine() -> str:
    """Motor que ejecuta el generador."""
    engine = _model_setting("motor")
    if engine not in ENGINES:
        admitted = " o ".join(f'"{name}"' for name in ENGINES)
        raise ValueError(f"Motor desconocido: '{engine}'. `motor` debe ser {admitted}.")
    return engine


def generator_model() -> str:
    """Nombre del modelo generador en el motor elegido."""
    return _model_setting("generador")


def model_settings() -> dict:
    """Los ajustes de [modelos] ya validados: config.local.toml manda sobre config.toml."""
    common = _read_config("config.toml")
    local = _read_config("config.local.toml")
    return {**common.get("modelos", {}), **local.get("modelos", {})}


def save_local_settings(changes: dict) -> None:
    """Cambia ajustes de [modelos] en config.local.toml sin tocar el resto del archivo."""
    path = ROOT / "config.local.toml"
    updated = preview_local_settings(changes)
    # Se sustituye de golpe: un corte no lo deja a medias.
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(updated.encode("utf-8"))
        os.replace(temporary, path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"No se pudo guardar {path.name}. Comprueba que no sea de solo lectura ni lo "
            f"tenga abierto otro programa. Detalle: {exc}"
        ) from exc


def preview_local_settings(changes: dict) -> str:
    """Cómo quedaría config.local.toml; ValueError si no se puede cambiar sin estropearlo."""
    path = ROOT / "config.local.toml"
    before = _read_config(path.name)
    text = path.read_bytes().decode("utf-8") if path.is_file() else ""
    updated = _with_settings(text, changes)
    expected = {**before, "modelos": {**before.get("modelos", {}), **changes}}
    try:
        saved = tomllib.loads(updated.removeprefix("\ufeff"))
    except tomllib.TOMLDecodeError:
        saved = None
    if saved != expected:
        raise ValueError(
            f"No se puede cambiar {path.name} sin estropearlo. Edítalo a mano: "
            "cada ajuste en su línea, debajo de [modelos]."
        )
    return updated


def _with_settings(text: str, changes: dict) -> str:
    """El TOML con esas líneas de [modelos] sustituidas o añadidas."""
    newline = "\r\n" if "\r\n" in text else "\n"
    if text and not text.endswith("\n"):
        text += newline
    if not re.search(r"^\ufeff?[ \t]*\[[ \t]*modelos[ \t]*\]", text, re.MULTILINE):
        text += (newline if text else "") + "[modelos]" + newline
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines)
                 if re.match(r"\ufeff?\s*\[\s*modelos\s*\]", line)) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].lstrip().startswith("[")),
               len(lines))
    for key, value in changes.items():
        written = json.dumps(value, ensure_ascii=False)
        setting = re.compile(
            rf"""(\s*{key}\s*=\s*)(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s#]+)(.*)""", re.DOTALL)
        for i in range(start, end):
            if match := setting.fullmatch(lines[i]):
                lines[i] = match[1] + written + match[2]
                break
        else:
            lines.insert(start, f"{key} = {written}" + newline.removesuffix("\n"))
            end += 1
    return "\n".join(lines)


def _read_config(filename: str) -> dict:
    """Lee un archivo de configuración y avisa de lo que no se entiende, en vez de ignorarlo."""
    path = ROOT / filename
    if not path.is_file():
        return {}
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{filename} no se puede leer (guárdalo en UTF-8): {exc}") from exc
    for name, value in config.items():
        if name in SETTINGS:
            raise ValueError(f"{filename}: `{name}` debe ir debajo de una línea [modelos].")
        if name != "modelos" or not isinstance(value, dict):
            raise ValueError(f"{filename}: no se reconoce `{name}`. Solo se admite la "
                             "sección [modelos].")
    for key, value in config.get("modelos", {}).items():
        if key not in SETTINGS:
            raise ValueError(f"{filename}: no se reconoce el ajuste `{key}` de [modelos]. "
                             f"Los admitidos son: {', '.join(SETTINGS)}.")
        if SETTINGS[key] is str and not (isinstance(value, str) and value.strip()):
            raise ValueError(f"{filename}: `{key}` debe ser un texto entre comillas.")
        # type() y no isinstance(): true también es un int.
        if SETTINGS[key] is int and not (type(value) is int and value > 0):
            raise ValueError(f"{filename}: `{key}` debe ser un número entero mayor que cero.")
    return config


def _model_setting(key: str) -> str:
    settings = model_settings()
    if key not in settings:
        raise ValueError(
            f"Falta un ajuste: indica `{key}` en la sección [modelos] de config.toml.")
    return settings[key]


def _print_status(status: str, completed: int | None = None, total: int | None = None) -> None:
    print(status)


def local_model_path(model_name: str, on_progress: ProgressCallback = _print_status) -> str:
    """Devuelve la carpeta del modelo ("org/modelo" -> models/org--modelo) y lo descarga si falta."""
    path = MODELS_DIR / model_name.replace("/", "--")
    if not (path / "config.json").is_file():
        _download(model_name, path, on_progress)
    return str(path)


def _download(model_name: str, path: Path, on_progress: ProgressCallback) -> None:
    # Se descarga en una carpeta provisional: la definitiva solo existe si la descarga se completó.
    partial = path.with_name(path.name + ".parcial")
    try:
        # Sin conexión, snapshot_download puede dar por buena una carpeta incompleta;
        # repo_info falla antes.
        info = HfApi().repo_info(model_name)
    except Exception as exc:
        raise _download_error(model_name, exc) from exc
    _check_format(model_name, [sibling.rfilename for sibling in info.siblings])
    on_progress(f"Descargando {model_name} en models/ (solo la primera vez)...", None, None)
    try:
        snapshot_download(
            model_name, revision=info.sha, local_dir=partial, ignore_patterns=IGNORED_FILES
        )
        # La caché de la descarga puede guardar trozos de intentos cortados.
        shutil.rmtree(partial / ".cache", ignore_errors=True)
        if path.is_dir():  # sin config.json: resto incompleto de una descarga antigua
            shutil.rmtree(path)
        partial.rename(path)
    except Exception as exc:
        raise _download_error(model_name, exc) from exc


def _check_format(model_name: str, files: list[str]) -> None:
    has_weights = any(fnmatch(name, pattern) and "/" not in name
                      for name in files for pattern in WEIGHT_FILES)
    if "config.json" not in files or not has_weights:
        raise RuntimeError(
            f"El modelo '{model_name}' no está en un formato que Transformers pueda cargar "
            "(config.json y pesos .safetensors o .bin); por ejemplo, solo trae GGUF. "
            "No se ha descargado."
        )


def _download_error(model_name: str, exc: Exception) -> RuntimeError:
    hint = f" {MISMATCH_HINT}" if ":" in model_name or "/" not in model_name else ""
    return RuntimeError(
        f"No se pudo descargar el modelo '{model_name}'. "
        f"Comprueba el nombre y la conexión y vuelve a intentarlo.{hint} Detalle: {exc}"
    )
