# scripts/dump_chunks.py
"""Vuelca los chunks del índice para construir el dataset de evaluación (Fase 6.1).

Uso:
    uv run python -m scripts.dump_chunks --index-dir data/indexes/eval_qdrant_db

Genera, en --out-dir (por defecto data/eval):
  chunks_dump.jsonl  -> un chunk por línea, con vista previa del contenido
  chunks_index.txt   -> índice compacto (una línea por chunk), cómodo de pegar en el chat
"""
import argparse
import json
from pathlib import Path

from src.embeddings.vector_store import VectorStore

PREVIEW_CHARS = 150


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vuelca los chunks de un índice Qdrant local.")
    parser.add_argument("--index-dir", default="data/indexes/qdrant_db", help="Carpeta del índice Qdrant local.")
    parser.add_argument("--collection", default="rag_collection", help="Nombre de la colección.")
    parser.add_argument("--out-dir", default="data/eval", help="Carpeta de salida.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store = VectorStore(collection_name=args.collection, persist_dir=args.index_dir)
    try:
        rows = []
        seen = set()
        for item in store.scroll_all():
            p = item["payload"]
            chunk_id = p.get("chunk_id")
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            content = p.get("content", "")
            rows.append({
                "chunk_id": chunk_id,
                "source": p.get("source"),
                "content_type": p.get("content_type"),
                "section": p.get("section"),
                "parent": p.get("parent"),
                "start_line": p.get("start_line"),
                "end_line": p.get("end_line"),
                "n_chars": len(content),
                "content": content,
                "preview": " ".join(content[:PREVIEW_CHARS].split()),
            })
    finally:
        store.close()

    rows.sort(key=lambda r: (r["source"] or "", r["start_line"] or 0))

    with open(out_dir / "chunks_dump.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "content"}, ensure_ascii=False) + "\n")

    with open(out_dir / "chunks_full.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(out_dir / "chunks_index.txt", "w", encoding="utf-8") as f:
        for r in rows:
            where = f"{r['source']}:{r['start_line']}-{r['end_line']}"
            label = r["section"] or r["parent"] or ""
            f.write(f"{r['chunk_id'][:8]} | {where} | {label} | {r['preview']}\n")

    print(f"{len(rows)} chunks volcados en {out_dir}")


if __name__ == "__main__":
    main()