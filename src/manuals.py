"""Catálogo de manuales oficiales y su descarga a la biblioteca, uno por carpeta.

La versión nueva se prepara en una carpeta oculta (la ingesta las ignora) y solo sustituye a
la anterior cuando está completa. De los archivos descargados no se ejecuta nada: solo se
escriben las páginas de documentación, siempre dentro de la carpeta del manual.
Solo se sustituye una carpeta que haya creado la descarga y en la que no se haya añadido nada.
"""
import codecs
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple
from urllib.parse import urljoin

USER_AGENT = "docs-downloader"
TIMEOUT_SECONDS = 60
# Holgados: hoy la descarga mayor ronda los 60 MB y ningún manual pasa de 20 MB de páginas.
MAX_DOWNLOAD_BYTES = 1024**3
MAX_PAGES_BYTES = 200 * 1024**2
# Lista lo que escribió la descarga. Sin extensión, así que la ingesta no la lee.
MARK = ".manual-descargado"


class DownloadError(Exception):
    """No se ha podido descargar el manual; el que hubiera sigue como estaba."""


@dataclass(frozen=True)
class Manual:
    title: str
    language: str
    license: str
    source: Callable[[], str]  # URL del archivo a descargar
    # Recibe la ruta de un archivo dentro del comprimido (sin su primera carpeta) y devuelve
    # con qué ruta guardarlo, o None si no es una página de documentación.
    page: Callable[[str], Optional[str]] = lambda path: None
    # Con menos se entiende que la fuente ha cambiado y no se sustituye lo que hubiera.
    min_pages: int = 1
    min_bytes: int = 0  # solo para el PDF
    # Recibe la ruta con la que se guarda una página y devuelve el título que le falta, o None.
    heading: Callable[[str], Optional[str]] = lambda path: None


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    response = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
    if not response.url.startswith("https://"):  # una redirección puede quitar el cifrado
        response.close()
        raise DownloadError(f"La descarga acaba en una dirección sin https: {response.url}")
    return response


def _find_link(page_url: str, pattern: str) -> str:
    with _open(page_url) as response:
        match = re.search(pattern, response.read().decode("utf-8", "replace"), re.DOTALL)
    if not match:
        raise DownloadError(f"No se encuentra el enlace de descarga en {page_url}")
    return urljoin(page_url, match.group(1))


def _markdown_under(*folders: str) -> Callable[[str], Optional[str]]:
    def page(path: str) -> Optional[str]:
        for folder in folders:
            if path.startswith(folder) and path.endswith(".md"):
                return path[len(folder):]
        return None

    return page


def _branch_archive(repository: str, branch: str) -> Callable[[], str]:
    return lambda: f"https://codeload.github.com/{repository}/tar.gz/refs/heads/{branch}"


def _python_page(path: str) -> Optional[str]:
    """Los textos, menos el índice general y las novedades con su changelog."""
    if not path.endswith(".txt") or path == "contents.txt" or path.startswith("whatsnew/"):
        return None
    return f"{path[:-4]}.md"


def _typescript_page(path: str) -> Optional[str]:
    """La documentación y la referencia de tsconfig, en inglés.

    Fuera las notas de cada versión y lo que la fuente marca como sustituido.
    """
    if "/release-notes/" in path or "/handbook-v1/" in path or path.endswith("/reference/Advanced Types.md"):
        return None
    option = _markdown_under("packages/tsconfig-reference/copy/en/")(path)
    if option:
        return f"tsconfig/{option}"
    return _markdown_under("packages/documentation/copy/en/")(path)


def _tsconfig_option(path: str) -> Optional[str]:
    """El nombre de la opción, que muchas páginas solo llevan en el nombre del archivo."""
    if not path.startswith("tsconfig/options/"):
        return None
    name = path.removeprefix("tsconfig/options/").removesuffix(".md").replace("/", ".")
    # La fuente la deja fuera de la carpeta de su grupo y el nombre solo no dice de quién es.
    return "typeAcquisition.enable" if name == "enable" else name


def _react_page(path: str) -> Optional[str]:
    """Las secciones "learn" y "reference", que conservan su nombre."""
    if not _markdown_under("src/content/learn/", "src/content/reference/")(path):
        return None
    return path.removeprefix("src/content/")


CATALOG = {
    "python": Manual(
        title="Python 3",
        language="inglés",
        license="PSF License Version 2; ejemplos de código, Zero-Clause BSD",
        source=lambda: _find_link("https://docs.python.org/3/download.html",
                                  r'href="(archives/[^"]*docs-text\.zip)"'),
        # La versión en texto conserva enteras las líneas de código; el lector de HTML las
        # parte en una línea por palabra. Se guarda como .md para que haya quien la lea.
        page=_python_page,
        min_pages=260,
    ),
    "typescript": Manual(
        title="TypeScript",
        language="inglés",
        license="CC BY 4.0; ejemplos de código, MIT",
        source=_branch_archive("microsoft/TypeScript-Website", "v2"),
        page=_typescript_page,
        heading=_tsconfig_option,
        min_pages=180,  # más que la referencia de tsconfig sola
    ),
    "javascript": Manual(
        title="JavaScript (MDN)",
        language="inglés",
        license="CC BY-SA 2.5; ejemplos de código, CC0 (MIT los anteriores al 20-08-2010)",
        source=_branch_archive("mdn/content", "main"),
        page=_markdown_under("files/en-us/web/javascript/"),
        min_pages=650,
    ),
    "react": Manual(
        title="React",
        language="inglés",
        license="CC BY 4.0",
        source=_branch_archive("reactjs/react.dev", "main"),
        page=_react_page,
        min_pages=90,
    ),
    "postgresql": Manual(
        title="PostgreSQL",
        language="inglés",
        license="PostgreSQL License",
        # El PDF de la versión marcada como actual, no el de una beta.
        source=lambda: _find_link("https://www.postgresql.org/docs/",
                                  r'/docs/current/.*?href="([^"]*-A4\.pdf)"'),
        min_bytes=7_000_000,
    ),
}


def download_manual(name: str, library_dir: Path) -> int:
    """Descarga el manual `name` en `library_dir/name` y devuelve cuántas páginas tiene.

    Raises:
        DownloadError: si no se puede descargar entero; la versión anterior no se toca.
    """
    manual = CATALOG[name]
    library_dir = Path(library_dir)
    target = library_dir / name
    backup = library_dir / f".{name}-anterior"
    try:
        library_dir.mkdir(parents=True, exist_ok=True)
        if backup.exists() and not target.exists():  # un corte en mitad de la sustitución
            backup.rename(target)
        _check_replaceable(target)
        for orphan in library_dir.glob(f".descarga-{name}-*"):  # de un cierre brusco
            shutil.rmtree(orphan, ignore_errors=True)
        with tempfile.TemporaryDirectory(
            prefix=f".descarga-{name}-", dir=library_dir, ignore_cleanup_errors=True
        ) as staging:
            url = manual.source()
            downloaded = Path(staging, "original")
            _fetch(url, downloaded)
            new = Path(staging, "manual")
            new.mkdir()
            if url.endswith(".pdf"):
                # Nombre fijo: el del enlace no es de fiar y cambia con cada versión.
                pages = _keep_pdf(downloaded, new / f"{name}.pdf", manual.min_bytes)
            else:
                pages = _extract_pages(downloaded, new, manual)
                on_disk = len(_files(new))
                if on_disk != pages:  # otra descarga del mismo manual borra lo provisional
                    raise DownloadError(f"La descarga ha quedado incompleta ({on_disk} de {pages} páginas). Repítela.")
                if pages < manual.min_pages:
                    raise _source_changed(f"solo trae {pages} páginas y se esperaban al menos {manual.min_pages}")
            (new / MARK).write_text("\n".join(_files(new)), encoding="utf-8")
            _check_replaceable(target)  # pueden haber añadido algo mientras se descargaba
            _replace(target, new, backup, Path(staging, "anterior"))
    except DownloadError:
        raise
    except PermissionError as exc:
        raise DownloadError(f"{exc}\nCierra los programas que tengan abiertos archivos de {target} y repite.") from exc
    # Red, disco o un archivo dañado: cada biblioteca lanza lo suyo.
    except Exception as exc:
        raise DownloadError(str(exc) or type(exc).__name__) from exc
    return pages


def _files(folder: Path) -> list:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def _check_replaceable(target: Path) -> None:
    """Sustituir la carpeta del manual no puede borrar nada que haya puesto otro."""
    present = set(_files(target))
    if not present and (target.is_dir() or not target.exists()):
        return
    try:
        downloaded = set((target / MARK).read_text(encoding="utf-8").splitlines())
    except (FileNotFoundError, NotADirectoryError, UnicodeDecodeError):
        raise DownloadError(f"{target} ya existe y no la ha creado esta orden, así que no se toca. "
                            "Muévela o cámbiale el nombre y repite.") from None
    added = sorted(present - downloaded - {MARK})
    if added:
        listed = ", ".join(added[:5]) + (f" y {len(added) - 5} más" if len(added) > 5 else "")
        raise DownloadError(f"En {target} hay archivos que no son de la descarga y se perderían: {listed}. "
                            "Sácalos de esa carpeta y repite.")


def _source_changed(detail: str) -> DownloadError:
    return DownloadError(f"La fuente parece haber cambiado: {detail}. No se guarda y se conserva la versión anterior.")


def _copy(source, destination: Path, limit: int) -> int:
    """Copia `source` en `destination` sin pasar de `limit` bytes y devuelve los copiados."""
    copied = 0
    with destination.open("wb") as file:
        while block := source.read(1024 * 1024):
            copied += len(block)
            if copied > limit:
                raise DownloadError("Lo descargado es demasiado grande")
            file.write(block)
    return copied


def _fetch(url: str, destination: Path) -> None:
    with _open(url) as response:
        received = _copy(response, destination, MAX_DOWNLOAD_BYTES)
        expected = response.headers.get("Content-Length")
    if expected is not None and received != int(expected):
        raise DownloadError("La descarga se ha cortado")


def _keep_pdf(downloaded: Path, destination: Path, min_bytes: int) -> int:
    with downloaded.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise DownloadError("Lo descargado no es un PDF")
    size = downloaded.stat().st_size
    if size < min_bytes:
        raise _source_changed(f"el PDF solo ocupa {size / 1e6:.1f} MB")
    downloaded.rename(destination)
    return 1


def _members(archive_path: Path) -> Iterator[Tuple[str, Callable]]:
    """Archivos normales del comprimido (ni carpetas ni enlaces) y cómo abrir cada uno."""
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield info.filename, lambda: archive.open(info)
    else:
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                if member.isfile():
                    yield member.name, lambda: archive.extractfile(member)


def _has_text(page: Path) -> bool:
    """Falso si solo tiene, como mucho, una cabecera sin descripción: nada que consultar."""
    content = page.read_bytes().removeprefix(codecs.BOM_UTF8)
    body = re.sub(rb"\A---\r?\n.*?\r?\n---", b"", content, flags=re.DOTALL)
    return bool(body.strip()) or b"oneline:" in content


def _extract_pages(archive_path: Path, folder: Path, manual: Manual) -> int:
    pages = set()  # el comprimido puede repetir una ruta
    remaining = MAX_PAGES_BYTES
    root = folder.resolve()
    for name, open_member in _members(archive_path):
        relative = manual.page(name.partition("/")[2])
        if relative is None:
            continue
        destination = folder / relative
        # Se mira dónde acaba de verdad, sea cual sea la forma de la ruta. "\\" y ":" se rechazan
        # aparte: en Windows son separador y flujo alternativo aunque el comprimido no lo sepa.
        if "\\" in name or ":" in name or not destination.resolve().is_relative_to(root):
            raise DownloadError(f"El archivo descargado intenta escribir fuera de su carpeta: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open_member() as content:
            remaining -= _copy(content, destination, remaining)
        if not _has_text(destination):
            destination.unlink()
            continue
        if title := manual.heading(relative):
            text = destination.read_bytes().removeprefix(codecs.BOM_UTF8)
            destination.write_bytes(f"# {title}\n\n".encode() + text)
        pages.add(destination)
    return len(pages)


def _replace(target: Path, new: Path, backup: Path, discard: Path) -> None:
    """Pone `new` en `target`; lo que hubiera acaba en `discard`, que se borra con lo provisional."""
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    try:
        new.rename(target)
    except BaseException:  # también Ctrl+C
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    # Apartarla de una vez evita que un borrado a medias se recupere luego como si fuera el manual.
    if backup.exists():
        with suppress(OSError):
            backup.rename(discard)
