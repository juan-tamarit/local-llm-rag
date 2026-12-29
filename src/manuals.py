"""Catálogo de manuales oficiales y su descarga a la biblioteca, uno por carpeta.

La versión nueva se prepara en una carpeta oculta (la ingesta las ignora) y solo sustituye a
la anterior cuando está completa. De los archivos descargados no se ejecuta nada: solo se
escriben las páginas de documentación, siempre dentro de la carpeta del manual.
"""
import re
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator, Optional, Tuple
from urllib.parse import urljoin

USER_AGENT = "docs-downloader"
TIMEOUT_SECONDS = 60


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


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)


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


CATALOG = {
    "python": Manual(
        title="Python 3",
        language="inglés",
        license="PSF License Version 2; ejemplos de código, Zero-Clause BSD",
        source=lambda: _find_link("https://docs.python.org/3/download.html",
                                  r'href="(archives/[^"]*docs-text\.zip)"'),
        # La versión en texto conserva enteras las líneas de código; el lector de HTML las
        # parte en una línea por palabra. Se guarda como .md para que haya quien la lea.
        # Fuera el índice general y las novedades con su changelog: mucho texto y nada que consultar.
        page=lambda path: f"{path[:-4]}.md"
        if path.endswith(".txt") and path != "contents.txt" and not path.startswith("whatsnew/") else None,
    ),
    "typescript": Manual(
        title="TypeScript",
        language="inglés",
        license="CC BY 4.0; ejemplos de código, MIT",
        source=_branch_archive("microsoft/TypeScript-Website", "v2"),
        # Fuera las notas de cada versión.
        page=lambda path: None if "/release-notes/" in path
        else _markdown_under("packages/documentation/copy/en/")(path),
    ),
    "javascript": Manual(
        title="JavaScript (MDN)",
        language="inglés",
        license="CC BY-SA 2.5",
        source=_branch_archive("mdn/content", "main"),
        page=_markdown_under("files/en-us/web/javascript/"),
    ),
    "react": Manual(
        title="React",
        language="inglés",
        license="CC BY 4.0",
        source=_branch_archive("reactjs/react.dev", "main"),
        # El nombre de la sección se conserva: "learn" y "reference".
        page=lambda path: path.removeprefix("src/content/")
        if _markdown_under("src/content/learn/", "src/content/reference/")(path) else None,
    ),
    "postgresql": Manual(
        title="PostgreSQL",
        language="inglés",
        license="PostgreSQL License",
        # El PDF de la versión marcada como actual, no el de una beta.
        source=lambda: _find_link("https://www.postgresql.org/docs/",
                                  r'/docs/current/.*?href="([^"]*-A4\.pdf)"'),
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
        with tempfile.TemporaryDirectory(prefix=".descarga-", dir=library_dir) as staging:
            url = manual.source()
            downloaded = Path(staging, "original")
            _fetch(url, downloaded)
            new = Path(staging, "manual")
            new.mkdir()
            if url.endswith(".pdf"):
                pages = _keep_pdf(downloaded, new / url.rsplit("/", 1)[1])
            else:
                pages = _extract_pages(downloaded, new, manual.page)
            if not pages:
                raise DownloadError("Lo descargado no contiene páginas de documentación")
            _replace(target, new, backup)
    except DownloadError:
        raise
    # Red, disco o un archivo dañado: cada biblioteca lanza lo suyo.
    except Exception as exc:
        raise DownloadError(str(exc) or type(exc).__name__) from exc
    return pages


def _fetch(url: str, destination: Path) -> None:
    with _open(url) as response, destination.open("wb") as file:
        shutil.copyfileobj(response, file)
        expected = response.headers.get("Content-Length")
    if expected is not None and destination.stat().st_size != int(expected):
        raise DownloadError("La descarga se ha cortado")


def _keep_pdf(downloaded: Path, destination: Path) -> int:
    with downloaded.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise DownloadError("Lo descargado no es un PDF")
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


def _extract_pages(archive_path: Path, folder: Path, page: Callable[[str], Optional[str]]) -> int:
    pages = 0
    for name, open_member in _members(archive_path):
        relative = page(name.partition("/")[2])
        if relative is None:
            continue
        # "\" y ":" son separadores o unidades en Windows aunque el comprimido no lo sepa.
        if name.startswith("/") or "\\" in name or ":" in name or ".." in PurePosixPath(name).parts:
            raise DownloadError(f"El archivo descargado intenta escribir fuera de su carpeta: {name}")
        destination = folder / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with open_member() as content, destination.open("wb") as file:
            shutil.copyfileobj(content, file)
        pages += 1
    return pages


def _replace(target: Path, new: Path, backup: Path) -> None:
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    try:
        new.rename(target)
    except OSError:
        if backup.exists():
            backup.rename(target)
        raise
    shutil.rmtree(backup, ignore_errors=True)
