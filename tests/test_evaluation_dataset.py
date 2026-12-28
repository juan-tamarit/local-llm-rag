"""Pruebas de src/evaluation/dataset.py (sin GPU ni modelos)."""

import copy
import json

from src.evaluation.dataset import (
    load_chunk_index,
    resolve_relevance,
    validate_dataset,
)

DATA = {
    "queries": [
        {
            "id": "q1",
            "query": "pregunta",
            "lang": "es",
            "category": "documentation",
            "answerable": "yes",
            "expected_answer": "algo",
            "relevant": [["x/a.md", 1, 5, "abcd1234", 3], ["x/a.md", 6, 9, "ffff0000", 1]],
        },
        {
            "id": "q2",
            "query": "otra",
            "lang": "en",
            "category": "unanswerable",
            "answerable": "no",
            "expected_answer": "no está",
            "relevant": [],
        },
    ]
}

CHUNKS = [
    {"chunk_id": "abcd1234-0000", "source": "x/a.md", "start_line": 1, "end_line": 5},
    {"chunk_id": "ffff0000-1111", "source": "x/a.md", "start_line": 6, "end_line": 9},
]


def _index(tmp_path, chunks=CHUNKS):
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
    return load_chunk_index(path)


def test_valid_dataset_has_no_errors():
    assert validate_dataset(DATA) == []


def test_invalid_grade_and_range():
    data = copy.deepcopy(DATA)
    data["queries"][0]["relevant"][0][4] = 5
    data["queries"][0]["relevant"][1][1] = 20  # start > end
    errors = validate_dataset(data)
    assert any("grado" in e for e in errors)
    assert any("rango" in e for e in errors)


def test_unanswerable_must_not_have_relevant():
    data = copy.deepcopy(DATA)
    data["queries"][1]["relevant"] = [["x/a.md", 1, 5, "abcd1234", 2]]
    assert any("answerable='no'" in e for e in validate_dataset(data))


def test_answerable_needs_positive_chunk():
    data = copy.deepcopy(DATA)
    data["queries"][0]["relevant"] = [["x/a.md", 1, 5, "abcd1234", 0]]
    assert any("necesita al menos" in e for e in validate_dataset(data))


def test_duplicate_id_and_missing_field():
    data = copy.deepcopy(DATA)
    data["queries"][1]["id"] = "q1"
    del data["queries"][1]["expected_answer"]
    errors = validate_dataset(data)
    assert any("duplicado" in e for e in errors)
    assert any("expected_answer" in e for e in errors)


def test_resolve_ok(tmp_path):
    resolved, problems = resolve_relevance(DATA, _index(tmp_path))
    assert problems == []
    assert resolved["q1"] == {"abcd1234-0000": 3, "ffff0000-1111": 1}
    assert resolved["q2"] == {}


def test_resolve_detects_prefix_drift(tmp_path):
    drifted = [dict(CHUNKS[0], chunk_id="99999999-0000"), CHUNKS[1]]
    resolved, problems = resolve_relevance(DATA, _index(tmp_path, drifted))
    assert any("esperaba abcd1234" in p for p in problems)
    assert "abcd1234-0000" not in resolved["q1"] and "99999999-0000" not in resolved["q1"]
    assert resolved["q1"] == {"ffff0000-1111": 1}


def test_resolve_detects_missing_anchor(tmp_path):
    resolved, problems = resolve_relevance(DATA, _index(tmp_path, CHUNKS[:1]))
    assert any("no hay chunk" in p for p in problems)
    assert resolved["q1"] == {"abcd1234-0000": 3}


def test_resolve_accepts_chunk_that_grew_upwards(tmp_path):
    """Un chunk que ahora incluye su decorador empieza antes que el ancla, pero es el mismo."""
    grown = [{**CHUNKS[0]}, {**CHUNKS[1], "start_line": 5}]
    resolved, problems = resolve_relevance(DATA, _index(tmp_path, grown))
    assert problems == []
    assert resolved["q1"] == {"abcd1234-0000": 3, "ffff0000-1111": 1}

    other_id = [CHUNKS[0], {**CHUNKS[1], "start_line": 5, "chunk_id": "eeee0000-1111"}]
    assert resolve_relevance(DATA, _index(tmp_path, other_id))[1]
