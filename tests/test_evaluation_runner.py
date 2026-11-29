"""Pruebas de src/evaluation/runner.py con un retriever simulado (sin GPU ni Qdrant)."""

import json
from types import SimpleNamespace

import pytest

from src.evaluation.runner import run_retrieval_eval


def _res(chunk_id, score=1.0):
    return SimpleNamespace(
        chunk_id=chunk_id,
        score=score,
        payload={"source": "x/a.md", "start_line": 1, "end_line": 2},
    )


class FakeRetriever:
    """Devuelve, para cada consulta, una lista fija de (chunk_id, score)."""

    def __init__(self, table):
        self.table = table

    def _search(self, query, limit=20, filters=None):
        return [_res(cid, score) for cid, score in self.table.get(query, [])][:limit]

    search_semantic = _search
    search_lexical = _search
    search_hybrid = _search


DATA = {
    "version": "test",
    "corpus": "c",
    "queries": [
        {"id": "q1", "query": "uno", "lang": "es", "category": "documentation", "answerable": "yes"},
        {"id": "q2", "query": "dos", "lang": "en", "category": "identifier", "answerable": "yes"},
        {"id": "q3", "query": "tres", "lang": "es", "category": "unanswerable", "answerable": "no"},
    ],
}
RELEVANCE = {"q1": {"a": 3}, "q2": {"b": 2}, "q3": {}}


def _table(q2_ranking=None):
    return {
        "uno": [("a", 0.9), ("x", 0.5)],
        "dos": q2_ranking or [("y", 0.8), ("b", 0.7)],
        "tres": [("z", 0.3)],
    }


def _run(table=None, **kwargs):
    return run_retrieval_eval(DATA, RELEVANCE, FakeRetriever(table or _table()), **kwargs)


def test_perfect_and_partial_ranking():
    result = _run(modes=["hybrid"])
    per_query = {r["id"]: r for r in result["modes"]["hybrid"]["per_query"]}
    assert per_query["q1"]["metrics"]["mrr@20"] == 1.0
    assert per_query["q2"]["metrics"]["mrr@20"] == pytest.approx(0.5)
    assert per_query["q1"]["first_relevant_rank"] == 1
    assert per_query["q2"]["first_relevant_rank"] == 2


def test_unanswerable_is_excluded_from_means_but_score_recorded():
    result = _run(modes=["hybrid"])
    summary = result["modes"]["hybrid"]["summary"]
    assert summary["overall"]["recall@20"]["n"] == 2
    assert summary["overall"]["recall@20"]["mean"] == 1.0
    assert summary["mean_top_score_by_answerable"]["no"] == 0.3
    q3 = result["modes"]["hybrid"]["per_query"][2]
    assert q3["metrics"]["mrr@20"] is None and q3["top_score"] == 0.3


def test_relevant_outside_top5_is_recorded():
    ranking = [(f"n{i}", 0.5) for i in range(6)] + [("b", 0.1)]
    result = _run(_table(ranking), modes=["lexical"])
    q2 = result["modes"]["lexical"]["per_query"][1]
    assert q2["first_relevant_rank"] == 7
    assert len(q2["top"]) == 5


def test_summary_by_category_and_lang():
    summary = _run(modes=["semantic"])["modes"]["semantic"]["summary"]
    assert summary["by_category"]["documentation"]["mrr@20"]["mean"] == 1.0
    assert summary["by_category"]["identifier"]["mrr@20"]["mean"] == pytest.approx(0.5)
    assert set(summary["by_lang"]) == {"es", "en"}


def test_only_requested_modes_run():
    assert list(_run(modes=["semantic", "hybrid"])["modes"]) == ["semantic", "hybrid"]


def test_result_is_json_serializable_and_has_metadata():
    result = _run(config={"index_dir": "x"})
    json.dumps(result)
    assert result["dataset_version"] == "test"
    assert result["config"] == {"index_dir": "x"}
    assert result["n_queries"] == 3


def test_invalid_arguments():
    with pytest.raises(ValueError):
        _run(limit=5)
    with pytest.raises(ValueError):
        _run(modes=["magia"])
