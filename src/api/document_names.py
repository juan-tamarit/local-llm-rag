"""Qué nombres de documento se admiten y a qué archivo de la biblioteca corresponden."""
import os
from pathlib import Path

from src.ingestion.factory import build_default_pipeline
from src.project import ENVIRONMENT_MARKS, IGNORED_DIRS
from src.sync import OFFICE_LOCK_PREFIX

EXTENSIONS = tuple(sorted(build_default_pipeline().readers))
# Lo que escribe la descarga de manuales, que deja de actualizar una carpeta con archivos ajenos.
MANUALS_FOLDER = "manuales"
MANUAL_MARK = ".manual-descargado"
MAX_NAME_LENGTH = 200  # Windows no admite rutas completas de más de 260
FORBIDDEN_CHARACTERS = set('\\:*?"<>|')
# Nombres que Windows reserva para dispositivos, con cualquier extensión.
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                  *(f"{port}{digit}" for port in ("COM", "LPT") for digit in "0123456789¹²³")}


class DocumentError(Exception):
    """Por qué no se puede hacer lo pedido, con su código HTTP."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def check_name(name: str) -> list[str]:
    """Las partes de una ruta relativa admisible dentro de la biblioteca."""
    parts = name.split("/")
    if len(name) > MAX_NAME_LENGTH:
        raise DocumentError(400, f"El nombre es demasiado largo (máximo {MAX_NAME_LENGTH}).")
    for part in parts:
        if (not part or part.endswith((".", " "))
                or any(c in FORBIDDEN_CHARACTERS or ord(c) < 32 for c in part)
                or part.split(".")[0].rstrip().upper() in RESERVED_NAMES):
            raise DocumentError(400, f"El nombre «{name}» no es válido.")
    # Lo que la ingesta no recorre se quedaría sin indexar.
    if any(folder.startswith(".") or folder in IGNORED_DIRS for folder in parts[:-1]):
        raise DocumentError(400, "Esa carpeta no se indexa: usa otra.")
    if Path(parts[-1]).suffix.lower() not in EXTENSIONS or parts[-1].startswith(OFFICE_LOCK_PREFIX):
        raise DocumentError(400, f"Solo se admiten documentos {', '.join(EXTENSIONS)}.")
    return parts


def locate(root: Path, name: str) -> Path:
    """El archivo de la biblioteca que se llama `name`, exista o no.

    Lo que ya existe en esa ruta tiene que llamarse igual, también en mayúsculas, y no ser
    un enlace: así no se escribe ni se borra fuera de la biblioteca ni con otro nombre.
    """
    path = root
    for part in check_name(name):
        same = [entry for entry in _entries(path) if entry.lower() == part.lower()]
        if same and part not in same:
            raise DocumentError(409, f"Ya existe «{same[0]}»: usa ese nombre.")
        path = path / part
        if os.path.lexists(path) and is_link(root, path):
            raise DocumentError(403, f"«{part}» es un enlace o un nombre abreviado: no se toca.")
        if any((path / mark).exists() for mark in ENVIRONMENT_MARKS):
            raise DocumentError(400, "Esa carpeta no se indexa: usa otra.")
    return path


def is_link(root: Path, path: Path) -> bool:
    """Si se llega a `path` por un enlace, una unión o un nombre corto de Windows (MANUAL~1)."""
    expected = os.path.normpath(os.path.join(os.path.realpath(root), path.relative_to(root)))
    return os.path.normcase(os.path.realpath(path)) != os.path.normcase(expected)


def is_managed(root: Path, name: str) -> bool:
    """Si pertenece a la descarga de manuales y no se sube ni se quita suelto."""
    parts = name.split("/")
    if parts[0].casefold() == MANUALS_FOLDER:
        return True
    return any((root.joinpath(*parts[:depth]) / MANUAL_MARK).exists() for depth in range(1, len(parts)))


def _entries(folder: Path) -> list[str]:
    try:
        return os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
