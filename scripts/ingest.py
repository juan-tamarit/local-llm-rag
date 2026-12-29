# scripts/ingest.py
"""Pone al día el índice de Qdrant: procesa solo los documentos nuevos o cambiados y borra los que faltan.

Uso (índice de desarrollo, valores por defecto):
    uv run python -m scripts.ingest

Uso (índice de evaluación sobre el corpus congelado):
    uv run python -m scripts.ingest --docs-dir data/eval_corpus --index-dir data/indexes/eval_qdrant_db

Si la carpeta no existe, está vacía o no comparte ningún documento con el índice, este no se
toca, salvo que se pida con --prune.
"""
import argparse
import logging

from src.embeddings.embedder import Embedder, MAX_SEQ_LENGTH
from src.embeddings.vector_store import VectorStore
from src.sync import WouldEmptyIndexError, sync_library

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

DEFAULT_DOCS_DIR = "data/documents"
DEFAULT_INDEX_DIR = "data/indexes/qdrant_db"
DEFAULT_COLLECTION = "rag_collection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indexa un corpus de documentos en Qdrant local.")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="Carpeta del corpus (raíz de las rutas relativas).")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Carpeta del índice Qdrant local.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Nombre de la colección.")
    parser.add_argument("--prune", action="store_true",
                        help="Borrar lo que tenga el índice aunque la carpeta falte, esté vacía o sea otra.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embedder = Embedder()
    store = VectorStore(collection_name=args.collection, persist_dir=args.index_dir)
    try:
        report = sync_library(args.docs_dir, store, embedder, prune=args.prune)
        total = store.count()
    except WouldEmptyIndexError as exc:
        raise SystemExit(f"{exc}\nEl índice no se ha tocado. Para borrar lo que tiene, repite con --prune.")
    finally:
        store.close()

    for source, reason in report.failed:
        print(f"No se ha podido leer {source}: {reason}")
    for source in report.empty:
        print(f"Sin texto que indexar: {source}")
    for source in report.removed:
        print(f"Quitado del índice: {source}")
    print(f"\nDocumentos nuevos: {len(report.added)} | actualizados: {len(report.updated)} "
          f"| quitados: {len(report.removed)} | sin cambios: {len(report.unchanged)} "
          f"| ilegibles: {len(report.failed)}")
    print(f"Chunks indexados: {report.chunks} | total en el índice: {total}")
    print(f"Índice: {args.index_dir} (colección '{args.collection}')")
    print(f"Chunks sobre {MAX_SEQ_LENGTH} tokens (se truncan al embeber): {report.truncated}")
    print(f"Tiempo de embeddings en CPU: {report.embed_seconds:.1f} s")


if __name__ == "__main__":
    main()
