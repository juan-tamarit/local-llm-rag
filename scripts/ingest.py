# scripts/ingest.py
"""Ingesta -> chunking -> embeddings -> indexación en Qdrant.

Uso (índice de desarrollo, valores por defecto):
    uv run python -m scripts.ingest

Uso (índice de evaluación sobre el corpus congelado):
    uv run python -m scripts.ingest --docs-dir data/eval_corpus --index-dir data/indexes/eval_qdrant_db
"""
import argparse
import logging
import time
from pathlib import Path

from src.ingestion.factory import build_default_pipeline
from src.processing.text_splitter import RecursiveTextSplitter
from src.processing.code_splitter import CodeSplitter
from src.embeddings.embedder import Embedder, MAX_SEQ_LENGTH
from src.embeddings.vector_store import VectorStore, chunk_to_payload

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ingest")

DEFAULT_DOCS_DIR = "data/documents"
DEFAULT_INDEX_DIR = "data/indexes/qdrant_db"
DEFAULT_COLLECTION = "rag_collection"
CODE_EXTENSIONS = {".py"}      # el chunker AST solo cubre Python (Fase 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indexa un corpus de documentos en Qdrant local.")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="Carpeta del corpus (raíz de las rutas relativas).")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="Carpeta del índice Qdrant local.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Nombre de la colección.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    docs_dir = Path(args.docs_dir).resolve()
    if not docs_dir.is_dir():
        raise SystemExit(f"No existe la carpeta del corpus: {docs_dir}")

    files = sorted(p for p in docs_dir.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"No hay archivos en {docs_dir}. Copia ahí tu corpus.")

    # source y document_id se calculan relativos a docs_dir (independientes de la ubicación del proyecto)
    pipeline = build_default_pipeline(base_dir=docs_dir)
    text_splitter = RecursiveTextSplitter()
    code_splitter = CodeSplitter()
    embedder = Embedder()
    store = VectorStore(collection_name=args.collection, persist_dir=args.index_dir)

    total_chunks = truncated = skipped = 0
    t_embed = 0.0
    try:
        for path in files:
            try:
                doc = pipeline.ingest_file(path)
            except Exception as exc:
                log.warning("Omitido %s: %s", path, exc)
                skipped += 1
                continue

            splitter = code_splitter if path.suffix.lower() in CODE_EXTENSIONS else text_splitter
            chunks = splitter.chunk(doc)
            if not chunks:
                log.warning("Sin chunks: %s", path)
                continue

            payloads = [chunk_to_payload(c) for c in chunks]
            texts = [p["content"] for p in payloads]
            truncated += sum(embedder.count_tokens(t) > MAX_SEQ_LENGTH for t in texts)

            t0 = time.perf_counter()
            vectors = embedder.embed_passages(texts)
            t_embed += time.perf_counter() - t0

            store.delete_by_document(payloads[0]["document_id"])   # reindexado limpio
            store.add_chunks(chunks, vectors)
            total_chunks += len(chunks)
            log.info("%s -> %d chunks", doc.source, len(chunks))

        print(f"\nArchivos: {len(files)} (omitidos: {skipped}) | chunks indexados: {total_chunks} "
              f"| total en el índice: {store.count()}")
        print(f"Índice: {args.index_dir} (colección '{args.collection}')")
        print(f"Chunks sobre {MAX_SEQ_LENGTH} tokens (se truncan al embeber): {truncated}")
        print(f"Tiempo de embeddings en CPU: {t_embed:.1f} s")
    finally:
        store.close()


if __name__ == "__main__":
    main()