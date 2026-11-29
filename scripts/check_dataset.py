# scripts/check_dataset.py
"""Valida el dataset de evaluación y comprueba sus anclas contra el volcado de chunks.

Uso:
    uv run python -m scripts.check_dataset
    uv run python -m scripts.check_dataset --dataset tests/eval/dataset_v1.json --chunks tests/eval/chunks_dump.jsonl
"""
import argparse
from collections import Counter

from src.evaluation.dataset import (
    load_chunk_index,
    load_dataset,
    resolve_relevance,
    validate_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valida el dataset de evaluación.")
    parser.add_argument("--dataset", default="tests/eval/dataset_v1.json")
    parser.add_argument("--chunks", default="tests/eval/chunks_dump.jsonl")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = load_dataset(args.dataset)

    errors = validate_dataset(data)
    if errors:
        print("ERRORES DE ESTRUCTURA:")
        for e in errors:
            print("  -", e)
        return 1

    queries = data["queries"]
    resolved, problems = resolve_relevance(data, load_chunk_index(args.chunks))

    print(f"Dataset {data.get('version')}: {len(queries)} preguntas")
    print("  por categoría:", dict(Counter(q["category"] for q in queries)))
    print("  por idioma:   ", dict(Counter(q["lang"] for q in queries)))
    print("  por respuesta:", dict(Counter(q["answerable"] for q in queries)))
    anchors = sum(len(q["relevant"]) for q in queries)
    print(f"  anclas: {anchors} ({anchors - len(problems)} resueltas)")

    uncertain = [(q["id"], ", ".join(q["uncertain"])) for q in queries if q.get("uncertain")]
    if uncertain:
        print(f"  preguntas con anclas por revisar a mano: {len(uncertain)}")

    if problems:
        print("\nPROBLEMAS CON LAS ANCLAS (¿cambió el corpus o el chunking?):")
        for p in problems:
            print("  -", p)
        return 1

    print("\nTodas las anclas se resuelven a un chunk_id actual.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
