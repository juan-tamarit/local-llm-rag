"""Un cambio propuesto por el modelo: leerlo, aplicarlo sobre el contenido y escribirlo sin riesgo."""
import difflib
import io
import os
import re
import stat
import tempfile
import tokenize
import warnings
from pathlib import Path

from src.project import is_secret, resolve_file

# Un fragmento actual y uno nuevo: se comprueba con exactitud y no obliga a repetir el archivo.
EDIT_FORMAT = """<<<<<<< SEARCH
lines copied exactly from the file
=======
the lines that replace them
>>>>>>> REPLACE"""
_MARKS = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
_BOM = b"\xef\xbb\xbf"
# Solo estos tres cortan líneas: str.splitlines también corta en saltos de página o U+2028.
LINES = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


class CannotApply(RuntimeError):
    """El mensaje dice por qué no se aplica."""


def parse_edit(answer: str) -> tuple[list[str], list[str]]:
    """Las líneas actuales y las nuevas de la respuesta, que ha de traer un único cambio."""
    lines = [_without_ending(line) for line in LINES.findall(answer)]
    marks = [(line.rstrip(), i) for i, line in enumerate(lines) if line.rstrip() in _MARKS]
    if [mark for mark, _ in marks] != list(_MARKS):
        raise CannotApply("La propuesta no sigue el formato: tiene que traer un único cambio, "
                          "con el fragmento actual y el nuevo.")
    start, middle, end = (i for _, i in marks)
    old, new = lines[start + 1:middle], lines[middle + 1:end]
    if not "".join(old).strip():
        raise CannotApply("La propuesta no sigue el formato: no dice qué fragmento cambiar.")
    return old, new


def apply_edit(data: bytes, old: list[str], new: list[str]) -> bytes:
    """El contenido con las líneas `old` cambiadas por las `new`. Las líneas que no cambian
    conservan sus bytes, salto incluido."""
    bom = _BOM if data.startswith(_BOM) else b""
    lines = LINES.findall(decode(data))
    texts = [_without_ending(line) for line in lines]
    size = len(old)
    found = [i for i in range(len(texts) - size + 1) if texts[i:i + size] == old]
    if not found:
        raise CannotApply("El fragmento que la propuesta quiere cambiar no está en el archivo "
                          "tal cual (líneas enteras, con los mismos espacios).")
    if len(found) > 1:
        raise CannotApply(f"El fragmento que la propuesta quiere cambiar está {len(found)} veces "
                          "en el archivo y no se sabe cuál es.")
    if old == new:
        raise CannotApply("La propuesta no cambia nada.")
    start = found[0]
    # El salto de las líneas añadidas donde no hay otro que copiar: el anterior más cercano.
    default = next((e for e in map(_ending, reversed(lines[:start])) if e),
                   _ending(lines[0]) or "\n")
    replaced = _replace_lines(lines[start:start + size], old, new, default)
    result = lines[:start] + replaced + lines[start + size:]
    # Un archivo sin salto final sigue sin él. Si lo tenía, cada línea ya trae el suyo.
    if result and not _ending(lines[-1]):
        result[-1] = _without_ending(result[-1])
    try:
        return bom + "".join(result).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CannotApply("La propuesta trae caracteres que no se pueden guardar.") from exc


def _replace_lines(lines: list[str], old: list[str], new: list[str], default: str) -> list[str]:
    result: list[str] = []
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            added = lines[i1:i2]
        else:
            # Cada línea nueva toma el salto de la que ocupa su sitio, o el de la más cercana.
            added = [text + (_ending(lines[max(min(i1 + n, i2 - 1), 0)]) or default)
                     for n, text in enumerate(new[j1:j2])]
        # La que era la última del archivo, sin salto, lo necesita si ahora le sigue otra.
        if added and result and not _ending(result[-1]):
            result[-1] += default
        result += added
    return result


def decode(data: bytes) -> str:
    """El texto del archivo. Solo UTF-8: en otra codificación no se garantiza conservarlo."""
    try:
        return data.removeprefix(_BOM).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CannotApply("El archivo no está en UTF-8 y no se puede garantizar que se "
                          "conserve su codificación.") from exc


def check_python_encoding(data: bytes) -> None:
    """Un .py puede declarar otra codificación aunque sus bytes valgan como UTF-8."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    except SyntaxError:
        encoding = None
    if encoding not in ("utf-8", "utf-8-sig"):
        raise CannotApply("El archivo declara una codificación que no es UTF-8 y no se "
                          "puede garantizar que se conserve.")


def syntax_error(data: bytes) -> str | None:
    """Por qué no compila como Python, sin ejecutarlo; None si compila."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(data, "<archivo>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return f"{exc.msg}, línea {exc.lineno}" if exc.lineno else exc.msg
    except (ValueError, RecursionError, MemoryError) as exc:
        return str(exc) or "código demasiado anidado"
    return None


def refuse_network(*paths: Path) -> None:
    """Solo mira el texto: consultar una ruta de red en el disco ya contacta con ese equipo."""
    for path in paths:
        for text in (str(path), os.path.abspath(path)):  # abspath: la carpeta actual puede ser de red
            if text.replace("\\", "/").startswith("//"):
                raise CannotApply(f"{path} es una ruta de red o de dispositivo y ahí no se escribe.")


def check_target(root: Path, file: Path) -> Path:
    """La ruta del archivo, si se puede escribir en él sin salir del proyecto ni tocar secretos.
    `root` va resuelta; `file` se entiende como en `preguntar --archivo`."""
    refuse_network(root, file)
    inside = root / file
    requested = Path(os.path.abspath(inside if inside.exists() else file))
    if os.name == "nt" and ":" in str(requested)[len(requested.drive):]:
        raise CannotApply(f"{requested} nombra un flujo alternativo de un archivo.")
    path = resolve_file(root, file)  # fuera del proyecto, secretos, binarios y tamaño
    # resolve_file solo mira de la carpeta del proyecto hacia dentro, y esa carpeta puede ser ya
    # una de secretos.
    if is_secret(path):
        raise CannotApply(f"{path} está en una carpeta de secretos y ahí no se escribe.")
    _refuse_links(root, requested)
    info = path.stat()
    if info.st_nlink > 1:
        raise CannotApply(f"{path} tiene más de un nombre (enlace duro) y no se toca.")
    if not info.st_mode & stat.S_IWUSR or not os.access(path, os.W_OK):
        raise CannotApply(f"{path} es de solo lectura.")
    return path


def _refuse_links(root: Path, path: Path) -> None:
    while not os.path.samefile(path, root):
        info = os.lstat(path)
        junction = getattr(info, "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)
        if stat.S_ISLNK(info.st_mode) or junction:
            raise CannotApply(f"{path} es un enlace y no se escribe a través de enlaces.")
        if path == path.parent:
            raise CannotApply(f"{path} está fuera de la carpeta del proyecto {root}.")
        path = path.parent


def write_if_unchanged(root: Path, file: Path, path: Path, before: bytes, after: bytes) -> None:
    """Sustituye el contenido de una vez, solo si `file` sigue siendo `path` y dice `before`."""
    def check() -> None:
        if check_target(root, file) != path or path.read_bytes() != before:
            raise CannotApply(f"{path} ha cambiado desde que se leyó. Repite la orden.")

    check()
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with open(descriptor, "wb") as stream:
            stream.write(after)
            stream.flush()
            os.fsync(stream.fileno())
        _copy_permissions(path, temporary)
        # ponytail: entre esta comprobación y el reemplazo quedan microsegundos en los que otro
        # programa podría cambiar el archivo; cerrarlo exige bloqueos propios de cada sistema.
        check()
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _copy_permissions(source: Path, target: str) -> None:
    info = source.stat()
    if os.name != "nt":
        os.chmod(target, stat.S_IMODE(info.st_mode))
        try:
            os.chown(target, info.st_uid, info.st_gid)
        except OSError:
            pass  # solo se puede si el archivo es propio
        return
    import ctypes
    from ctypes import wintypes

    security, dacl = ctypes.WinDLL("advapi32", use_last_error=True), 4
    needed = wintypes.DWORD()
    security.GetFileSecurityW(str(source), dacl, None, 0, ctypes.byref(needed))
    descriptor = ctypes.create_string_buffer(needed.value)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not (security.GetFileSecurityW(str(source), dacl, descriptor, needed, ctypes.byref(needed))
            and security.SetFileSecurityW(target, dacl, descriptor)
            and kernel.SetFileAttributesW(target, info.st_file_attributes)):
        raise ctypes.WinError(ctypes.get_last_error())


def _ending(line: str) -> str:
    return line[len(_without_ending(line)):]


def _without_ending(line: str) -> str:
    return line.rstrip("\r\n")
