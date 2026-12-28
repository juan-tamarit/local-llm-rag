"""Dataset de evaluación: carga, validación y resolución de anclas a `chunk_id` (Fase 6.1).

Cada fragmento relevante se guarda en el dataset como ancla estable
`[source, start_line, end_line, chunk_prefix, grade]`. El `chunk_id` completo depende del
chunking (índice del chunk dentro del documento), así que se resuelve contra el volcado
del índice (`chunks_dump.jsonl`) y el prefijo sirve para detectar deriva.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

GRADES = (0, 1, 2, 3)
ANSWERABLE = ("yes", "partial", "no")
CATEGORIES = (
    "identifier",
    "code",
    "documentation",
    "multi_source",
    "ambiguous",
    "partial",
    "unanswerable",
)
LANGS = ("es", "en")
REQUIRED_QUERY_FIELDS = ("id", "query", "lang", "category", "answerable", "expected_answer", "relevant")


def load_dataset(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate_anchor(qid: str, item: Any) -> list[str]:
    if not (isinstance(item, list) and len(item) == 5):
        return [f"{qid}: ancla mal formada (se esperan 5 campos): {item!r}"]
    source, start, end, prefix, grade = item
    errors = []
    if not isinstance(source, str) or not source:
        errors.append(f"{qid}: source inválido en {item!r}")
    if not (isinstance(start, int) and isinstance(end, int)) or start > end:
        errors.append(f"{qid}: rango de líneas inválido en {item!r}")
    if not isinstance(prefix, str) or not prefix:
        errors.append(f"{qid}: chunk_prefix inválido en {item!r}")
    if grade not in GRADES:
        errors.append(f"{qid}: grado fuera de 0-3 en {item!r}")
    return errors


def validate_dataset(data: dict[str, Any]) -> list[str]:
    """Devuelve la lista de errores de estructura (vacía si el dataset es válido)."""
    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        return ["El dataset no tiene 'queries'."]

    errors: list[str] = []
    seen: set[str] = set()
    for i, q in enumerate(queries):
        qid = str(q.get("id", f"#{i}"))
        for field in REQUIRED_QUERY_FIELDS:
            if field not in q:
                errors.append(f"{qid}: falta el campo '{field}'")
        if qid in seen:
            errors.append(f"{qid}: id duplicado")
        seen.add(qid)
        if q.get("lang") not in LANGS:
            errors.append(f"{qid}: lang debe ser uno de {LANGS}")
        if q.get("category") not in CATEGORIES:
            errors.append(f"{qid}: category debe ser una de {CATEGORIES}")
        if q.get("answerable") not in ANSWERABLE:
            errors.append(f"{qid}: answerable debe ser uno de {ANSWERABLE}")

        relevant = q.get("relevant", [])
        valid_items = []
        for item in relevant:
            anchor_errors = _validate_anchor(qid, item)
            errors.extend(anchor_errors)
            if not anchor_errors:
                valid_items.append(item)

        has_positive = any(item[4] > 0 for item in valid_items)
        if q.get("answerable") == "no" and has_positive:
            errors.append(f"{qid}: answerable='no' no debe tener fragmentos relevantes (grado > 0)")
        if q.get("answerable") in ("yes", "partial") and not has_positive:
            errors.append(f"{qid}: answerable='{q.get('answerable')}' necesita al menos un fragmento con grado > 0")
    return errors


def load_chunk_index(path: str | Path) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
    """Indexa el volcado `chunks_dump.jsonl` por (source, start_line, end_line)."""
    index: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row["source"], row["start_line"], row["end_line"])
            index.setdefault(key, []).append(row)
    return index


def _grown_chunks(
    chunk_index: dict[tuple[str, int, int], list[dict[str, Any]]],
    source: str,
    start: int,
    end: int,
    prefix: str,
) -> list[dict[str, Any]]:
    """Chunks del ancla que ahora empiezan antes, por incluir el decorador."""
    return [
        row
        for (row_source, row_start, row_end), rows in chunk_index.items()
        if row_source == source and row_end == end and row_start < start
        for row in rows
        if row["chunk_id"].startswith(prefix)
    ]


def resolve_relevance(
    data: dict[str, Any],
    chunk_index: dict[tuple[str, int, int], list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Traduce las anclas a `{query_id: {chunk_id: grado}}` (formato de `metrics.py`).

    Devuelve también los problemas encontrados: ancla sin chunk, rango ambiguo o prefijo que
    no coincide con el `chunk_id` actual (deriva del chunking). Una ancla con problema no
    se incluye en el resultado.
    """
    resolved: dict[str, dict[str, int]] = {}
    problems: list[str] = []
    for q in data["queries"]:
        qid = q["id"]
        relevance: dict[str, int] = {}
        for source, start, end, prefix, grade in q["relevant"]:
            rows = chunk_index.get((source, start, end)) or _grown_chunks(chunk_index, source, start, end, prefix)
            if not rows:
                problems.append(f"{qid}: no hay chunk en {source}:{start}-{end}")
                continue
            if len(rows) > 1:
                problems.append(f"{qid}: rango ambiguo {source}:{start}-{end} ({len(rows)} chunks)")
                continue
            chunk_id = rows[0]["chunk_id"]
            if not chunk_id.startswith(prefix):
                problems.append(
                    f"{qid}: {source}:{start}-{end} tiene chunk_id {chunk_id[:8]} y el dataset esperaba {prefix}"
                )
                continue
            relevance[chunk_id] = max(grade, relevance.get(chunk_id, 0))
        resolved[qid] = relevance
    return resolved, problems
