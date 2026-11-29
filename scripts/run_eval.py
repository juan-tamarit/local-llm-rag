# scripts/run_eval.py
"""Evalúa la recuperación (semántica, léxica e híbrida) sobre el corpus congelado.

Uso:
    uv run python -m scripts.run_eval
    uv run python -m scripts.run_eval --label baseline --modes semantic lexical hybrid

Requiere haber indexado antes el corpus de evaluación:
    uv run python -m scripts.ingest --docs-dir tests/eval/corpus --index-dir data/indexes/eval_qdrant_db
"""
import argparse
import json
import logging
from pathlib import Path

from src.embeddings.embedder import Embedder
from src.embeddings.vector_store import VectorStore
from src.evaluation.dataset import (
    load_chunk_index,
    load_dataset,
    resolve_relevance,
    validate_dataset,
)
from src.evaluation.runner import MIN_LIMIT, MODE_METHODS, run_retrieval_eval
from src.retrieval.hybrid import HybridRetriever

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

METRICS = ("recall@20", "mrr@20", "ndcg@5", "precision@5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación de recuperación (Fase 6).")
    parser.add_argument("--dataset", default="tests/eval/dataset_v1.json")
    parser.add_argument("--chunks", default="tests/eval/chunks_dump.jsonl")
    parser.add_argument("--index-dir", default="data/indexes/eval_qdrant_db")
    parser.add_argument("--collection", default="rag_collection")
    parser.add_argument("--out-dir", default="tests/eval/results")
    parser.add_argument("--limit", type=int, default=MIN_LIMIT)
    parser.add_argument("--modes", nargs="+", default=list(MODE_METHODS), choices=list(MODE_METHODS))
    parser.add_argument("--label", default="", help="Etiqueta que se añade al nombre del archivo de resultados.")
    return parser.parse_args()


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def print_report(result: dict) -> None:
    modes = list(result["modes"])
    print(f"\nEvaluación {result['evaluation_id']} | dataset {result['dataset_version']} | "
          f"{result['n_queries']} consultas")

    overall = {m: result["modes"][m]["summary"]["overall"] for m in modes}
    n_by_metric = {k: overall[modes[0]][k]["n"] for k in METRICS}
    print(f"\nGlobal (consultas con fragmentos relevantes: {n_by_metric['recall@20']})")
    print(f"{'modo':<10}" + "".join(f"{k:>14}" for k in METRICS))
    for m in modes:
        print(f"{m:<10}" + "".join(f"{_fmt(overall[m][k]['mean']):>14}" for k in METRICS))

    categories = list(result["modes"][modes[0]]["summary"]["by_category"])
    print("\nnDCG@5 por categoría")
    print(f"{'categoría':<16}" + "".join(f"{m:>12}" for m in modes))
    for cat in categories:
        cells = []
        for m in modes:
            cell = result["modes"][m]["summary"]["by_category"][cat]["ndcg@5"]
            cells.append(f"{_fmt(cell['mean']):>12}")
        print(f"{cat:<16}" + "".join(cells))

    print("\nConsultas sin ningún fragmento relevante en el top 5 (el contexto RAG usa 5)")
    for m in modes:
        bad = []
        for row in result["modes"][m]["per_query"]:
            if row["answerable"] == "no":
                continue
            rank = row["first_relevant_rank"]
            if rank is None or rank > 5:
                bad.append(f"{row['id']}({'-' if rank is None else rank})")
        print(f"  {m:<9} {len(bad):>2}: {' '.join(bad) if bad else 'ninguna'}")

    print("\nMedia de la puntuación del primer resultado según la respuesta (yes / partial / no)")
    for m in modes:
        print(f"  {m:<9} {result['modes'][m]['summary']['mean_top_score_by_answerable']}")


def main() -> int:
    args = parse_args()

    data = load_dataset(args.dataset)
    errors = validate_dataset(data)
    if errors:
        print("Dataset inválido:\n  " + "\n  ".join(errors))
        return 1
    relevance, problems = resolve_relevance(data, load_chunk_index(args.chunks))
    if problems:
        print("Las anclas no coinciden con el índice (ejecuta scripts.check_dataset):\n  " + "\n  ".join(problems))
        return 1

    embedder = Embedder()
    store = VectorStore(collection_name=args.collection, persist_dir=args.index_dir)
    try:
        retriever = HybridRetriever(embedder=embedder, vector_store=store)
        retriever.refresh()  # construye BM25 desde el índice
        config = {
            "index_dir": args.index_dir,
            "collection": args.collection,
            "chunks_in_index": store.count(),
            "rrf_k": getattr(retriever, "rrf_k", None),
        }
        result = run_retrieval_eval(data, relevance, retriever, args.modes, args.limit, config)
    finally:
        store.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.label}" if args.label else ""
    out_path = out_dir / f"{result['evaluation_id']}{suffix}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print_report(result)
    print(f"\nResultados guardados en {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
