"""Runner de evaluación de recuperación (Fase 6.3).

Ejecuta las consultas del dataset contra un retriever ya construido y calcula las métricas
de `metrics.py` para cada modo (semántico, léxico, híbrido). No conoce Qdrant ni los
modelos: recibe cualquier objeto con `search_semantic`, `search_lexical` y `search_hybrid`
que devuelvan resultados con `chunk_id`, `score` y `payload`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping, Sequence

from src.evaluation.metrics import aggregate, evaluate_query

MODE_METHODS = {
    "semantic": "search_semantic",
    "lexical": "search_lexical",
    "hybrid": "search_hybrid",
}
MIN_LIMIT = 20  # las métricas por defecto son @20
TOP_DETAIL = 5  # los 5 primeros se guardan con detalle (el contexto RAG usa 5 fragmentos)


def _first_relevant_rank(ranked: Sequence[str], relevance: Mapping[str, int]) -> int | None:
    seen: set[str] = set()
    position = 0
    for chunk_id in ranked:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        position += 1
        if relevance.get(chunk_id, 0) > 0:
            return position
    return None


def _detail(result: Any, relevance: Mapping[str, int]) -> dict[str, Any]:
    payload = getattr(result, "payload", None) or {}
    return {
        "chunk_id": result.chunk_id[:8],
        "where": f"{payload.get('source')}:{payload.get('start_line')}-{payload.get('end_line')}",
        "score": round(float(result.score), 4),
        "grade": relevance.get(result.chunk_id, 0),
    }


def evaluate_mode(
    queries: Sequence[Mapping[str, Any]],
    relevance: Mapping[str, Mapping[str, int]],
    search,
    limit: int = MIN_LIMIT,
) -> list[dict[str, Any]]:
    """Ejecuta todas las consultas con una función de búsqueda y calcula sus métricas."""
    rows = []
    for q in queries:
        results = list(search(q["query"], limit=limit))
        ranked = [r.chunk_id for r in results]
        rel = relevance[q["id"]]
        rows.append({
            "id": q["id"],
            "category": q["category"],
            "lang": q["lang"],
            "answerable": q["answerable"],
            "metrics": evaluate_query(ranked, rel),
            "first_relevant_rank": _first_relevant_rank(ranked, rel),
            "top_score": round(float(results[0].score), 4) if results else None,
            "n_results": len(results),
            "ranked": ranked,
            "top": [_detail(r, rel) for r in results[:TOP_DETAIL]],
        })
    return rows


def _group(per_query: Sequence[dict[str, Any]], key: str) -> dict[str, dict]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        groups[row[key]].append(row["metrics"])
    return {name: aggregate(rows) for name, rows in sorted(groups.items())}


def _mean_top_score(per_query: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Media de la puntuación del primer resultado según la disponibilidad de la respuesta.

    Sirve para estudiar un posible umbral de relevancia (TECH_STACK.md 7.3): si las consultas
    sin respuesta (`no`) tuvieran puntuaciones claramente más bajas, un umbral sería viable.
    """
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in per_query:
        if row["top_score"] is not None:
            buckets[row["answerable"]].append(row["top_score"])
    return {k: round(sum(v) / len(v), 4) for k, v in sorted(buckets.items())}


def summarize(per_query: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "overall": aggregate([row["metrics"] for row in per_query]),
        "by_category": _group(per_query, "category"),
        "by_lang": _group(per_query, "lang"),
        "mean_top_score_by_answerable": _mean_top_score(per_query),
    }


def run_retrieval_eval(
    data: Mapping[str, Any],
    relevance: Mapping[str, Mapping[str, int]],
    retriever: Any,
    modes: Sequence[str] = tuple(MODE_METHODS),
    limit: int = MIN_LIMIT,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evalúa los modos indicados y devuelve un resultado serializable a JSON."""
    if limit < MIN_LIMIT:
        raise ValueError(f"limit debe ser >= {MIN_LIMIT} para que Recall@20 y MRR@20 tengan sentido")
    unknown = [m for m in modes if m not in MODE_METHODS]
    if unknown:
        raise ValueError(f"Modos desconocidos: {unknown}. Disponibles: {list(MODE_METHODS)}")

    now = datetime.now()
    result: dict[str, Any] = {
        "evaluation_id": f"eval_{now.strftime('%Y%m%d_%H%M%S')}",
        "date": now.isoformat(timespec="seconds"),
        "dataset_version": data.get("version"),
        "corpus": data.get("corpus"),
        "n_queries": len(data["queries"]),
        "limit": limit,
        "config": dict(config or {}),
        "modes": {},
    }
    for mode in modes:
        search = getattr(retriever, MODE_METHODS[mode])
        per_query = evaluate_mode(data["queries"], relevance, search, limit)
        result["modes"][mode] = {"summary": summarize(per_query), "per_query": per_query}
    return result
