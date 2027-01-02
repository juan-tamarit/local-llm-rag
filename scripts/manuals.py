"""Enseña el catálogo de manuales oficiales, o descarga los que se elijan.

    uv run python -m scripts.manuals
    uv run python -m scripts.manuals python react

Se guardan en data/documents/manuales/, uno por carpeta. Repetir la orden los actualiza.
"""
import argparse
import sys
from pathlib import Path

from src.manuals import CATALOG, DownloadError, download_manual

# La de scripts/ingest.py; importarla de allí cargaría PyTorch solo para enseñar el catálogo.
DEFAULT_DOCS_DIR = "data/documents"


def show() -> None:
    for name, manual in CATALOG.items():
        print(f"{name:12}{manual.title} | idioma: {manual.language} | licencia: {manual.license}")
    print("\nPara descargar: uv run python -m scripts.manuals <nombre> [<nombre> ...]")


def download(names: list[str], library_dir: Path) -> None:
    failed = False
    for name in names:
        print(f"Descargando {name}...", flush=True)
        try:
            pages = download_manual(name, library_dir)
        except DownloadError as exc:
            failed = True
            print(f"No se ha podido descargar {name}: {exc}\nSi ya lo tenías, sigue como estaba.")
        else:
            print(f"{name}: {pages} páginas en {library_dir / name}")
    print("\nPara que el asistente los consulte: uv run python -m scripts.ingest")
    if failed:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scripts.manuals", description=__doc__.splitlines()[0])
    parser.add_argument("manuales", nargs="*", help="manuales a descargar; sin ninguno, se enseña el catálogo")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="carpeta de documentos de la biblioteca")
    args = parser.parse_args(argv)
    unknown = [name for name in args.manuales if name not in CATALOG]
    if unknown:
        sys.exit(f"No está en el catálogo: {', '.join(unknown)}. Disponibles: {', '.join(CATALOG)}")
    if not args.manuales:
        show()
        return
    try:
        download(list(dict.fromkeys(args.manuales)), Path(args.docs_dir) / "manuales")
    except KeyboardInterrupt:
        sys.exit("\nCancelado: los manuales a medias siguen como estaban.")


if __name__ == "__main__":
    main()
