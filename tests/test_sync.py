"""Actualizar la biblioteca procesando solo lo que ha cambiado (embedder simulado, Qdrant en carpeta temporal)."""
import pytest

from src import sync
from src.embeddings.vector_store import VectorStore


class FakeEmbedder:
    model_name = "simulado"

    def __init__(self):
        self.texts = []

    def count_tokens(self, text):
        return len(text.split())

    def embed_passages(self, texts):
        self.texts += texts
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# A\n\nuno", encoding="utf-8")
    (folder / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return folder


@pytest.fixture
def store(tmp_path):
    s = VectorStore("test", str(tmp_path / "index"), vector_size=4)
    yield s
    s.close()


def run(docs, store, **kwargs):
    embedder = FakeEmbedder()
    return sync.sync_library(docs, store, embedder, **kwargs), embedder


def contents(store):
    return sorted(p["payload"]["content"] for p in store.scroll_all())


def test_second_run_without_changes_embeds_nothing(docs, store):
    first, _ = run(docs, store)
    second, embedder = run(docs, store)

    assert first.added == ["a.md", "b.py"]
    assert second.unchanged == ["a.md", "b.py"]
    assert embedder.texts == []


def test_modified_document_is_replaced_and_deleted_one_disappears(docs, store):
    (docs / "a.md").write_text("# A\n\nuno\n\n# B\n\ndos", encoding="utf-8")
    run(docs, store)
    (docs / "a.md").write_text("# C\n\ntres", encoding="utf-8")
    (docs / "b.py").unlink()

    report, _ = run(docs, store)

    assert report.updated == ["a.md"]
    assert report.removed == ["b.py"]
    assert contents(store) == ["# C\n\ntres"]


def test_document_left_without_text_is_removed_from_index(docs, store):
    run(docs, store)
    (docs / "a.md").write_text("", encoding="utf-8")

    report, _ = run(docs, store)

    assert report.empty == ["a.md"]
    assert [d["source"] for d in store.list_documents().values()] == ["b.py"]


@pytest.mark.parametrize("delete_folder", [False, True])
def test_missing_or_empty_folder_keeps_index_unless_pruning(docs, store, delete_folder):
    run(docs, store)
    for path in docs.iterdir():
        path.unlink()
    (docs / ".gitkeep").write_text("")
    if delete_folder:
        (docs / ".gitkeep").unlink()
        docs.rmdir()

    with pytest.raises(sync.WouldEmptyIndexError):
        run(docs, store)
    assert store.count() == 2

    report, _ = run(docs, store, prune=True)
    assert report.removed == ["a.md", "b.py"]
    assert store.count() == 0


def test_another_folder_does_not_wipe_the_index_unless_pruning(docs, store, tmp_path):
    run(docs, store)
    other = tmp_path / "otra"
    other.mkdir()
    (other / "c.md").write_text("# Otra biblioteca", encoding="utf-8")

    with pytest.raises(sync.WouldEmptyIndexError, match="otra carpeta"):
        run(other, store)
    assert {d["source"] for d in store.list_documents().values()} == {"a.md", "b.py"}

    report, _ = run(other, store, prune=True)
    assert (report.added, report.removed) == (["c.md"], ["a.md", "b.py"])


def test_unsupported_files_and_dependency_folders_are_skipped(docs, store):
    (docs / "foto.png").write_bytes(b"x")
    (docs / "~$informe.docx").write_bytes(b"x")
    for folder in (".git", ".venv", "node_modules", "bower_components", "__pycache__", "entorno",
                   "conda", "lib/site-packages"):
        (docs / folder).mkdir(parents=True)
        (docs / folder / "x.md").write_text("# no", encoding="utf-8")
    (docs / "entorno" / "pyvenv.cfg").write_text("")
    (docs / "conda" / "conda-meta").mkdir()

    report, _ = run(docs, store)

    assert report.added == ["a.md", "b.py"]
    assert report.failed == []


def test_unreadable_document_is_reported_and_the_rest_continues(docs, store):
    (docs / "0.pdf").write_bytes(b"esto no es un pdf")

    report, _ = run(docs, store)

    assert [source for source, _ in report.failed] == ["0.pdf"]
    assert report.added == ["a.md", "b.py"]


@pytest.mark.parametrize("unmarked", [False, True])
def test_unreadable_new_version_keeps_the_previous_one(docs, store, monkeypatch, unmarked):
    run(docs, store)
    if unmarked:
        remove_marks(store)
    (docs / "a.md").write_text("# A\n\ncambiado", encoding="utf-8")
    fail_reading(monkeypatch, "a.md")

    report, _ = run(docs, store)

    assert [source for source, _ in report.failed] == ["a.md"]
    assert "# A\n\nuno" in contents(store)


def test_unreadable_folder_keeps_its_documents(docs, store, monkeypatch):
    (docs / "sub").mkdir()
    (docs / "sub" / "c.md").write_text("# C\n\ntres", encoding="utf-8")
    run(docs, store)
    real_walk = sync.os.walk

    def walk(top, onerror):
        for folder, dirs, files in real_walk(top, onerror=onerror):
            if "sub" in dirs:
                dirs.remove("sub")
                onerror(PermissionError(13, "denegado", str(docs.resolve() / "sub")))
            yield folder, dirs, files

    monkeypatch.setattr(sync.os, "walk", walk)
    report, _ = run(docs, store)

    assert [source for source, _ in report.failed] == ["sub"]
    assert report.removed == []
    assert store.count() == 3


def remove_marks(store):
    """Deja el índice como los creados antes de que se guardaran las marcas."""
    store.client.delete_payload(
        "test", keys=["content_hash", "index_version", "document_chunks"],
        points=[p["id"] for p in store.scroll_all()],
    )


def fail_reading(monkeypatch, name):
    real = sync.build_default_pipeline

    def build(base_dir):
        pipeline = real(base_dir=base_dir)
        ingest = pipeline.ingest_file

        def ingest_file(path):
            if path.name == name:
                raise PermissionError("denegado")
            return ingest(path)

        pipeline.ingest_file = ingest_file
        return pipeline

    monkeypatch.setattr(sync, "build_default_pipeline", build)


def test_unreadable_document_left_halfway_is_removed(docs, store, monkeypatch):
    run(docs, store)
    a = next(p for p in store.scroll_all() if p["payload"]["source"] == "a.md")
    store.client.set_payload("test", {"document_chunks": 2}, points=[a["id"]])
    fail_reading(monkeypatch, "a.md")

    run(docs, store)

    assert [d["source"] for d in store.list_documents().values()] == ["b.py"]


class Interrupted(Exception):
    pass


@pytest.mark.parametrize("batches_written", [0, 1])
def test_interrupted_run_is_completed_by_the_next_one(docs, store, monkeypatch, batches_written):
    """Corte entre borrar y añadir (0 lotes) o entre lotes (1), con el archivo devuelto a como estaba."""
    long_text = "\n\n".join(f"# T{n}\n\ntexto {n}" for n in range(200))
    (docs / "a.md").write_text(long_text, encoding="utf-8")
    run(docs, store)
    complete = contents(store)
    (docs / "a.md").write_text(long_text + "\n\nfin", encoding="utf-8")
    real_upsert = store.client.upsert
    calls = []

    def upsert(**kwargs):
        if len(calls) == batches_written:
            raise Interrupted
        calls.append(1)
        real_upsert(**kwargs)

    monkeypatch.setattr(store.client, "upsert", upsert)
    with pytest.raises(Interrupted):
        run(docs, store)
    monkeypatch.undo()
    assert contents(store) != complete
    (docs / "a.md").write_text(long_text, encoding="utf-8")

    run(docs, store)

    assert contents(store) == complete


def test_interrupted_run_with_removed_documents_is_completed_by_the_next_one(docs, store, monkeypatch):
    """El corte se lleva el único documento que el índice y la carpeta tenían en común."""
    run(docs, store)
    (docs / "a.md").write_text("# C\n\ntres", encoding="utf-8")
    (docs / "b.py").unlink()

    def upsert(**kwargs):
        raise Interrupted

    monkeypatch.setattr(store.client, "upsert", upsert)
    with pytest.raises(Interrupted):
        run(docs, store)
    monkeypatch.undo()

    run(docs, store)

    assert contents(store) == ["# C\n\ntres"]


def test_change_in_chunking_reprocesses_everything(docs, store, monkeypatch):
    run(docs, store)
    monkeypatch.setattr(sync, "index_version", lambda model_name: "otro-troceado")

    report, _ = run(docs, store)

    assert report.updated == ["a.md", "b.py"]


def test_index_without_marks_is_reprocessed_keeping_chunk_ids(docs, store):
    run(docs, store)
    ids = {p["payload"]["chunk_id"] for p in store.scroll_all()}
    remove_marks(store)

    report, _ = run(docs, store)

    assert report.updated == ["a.md", "b.py"]
    assert {p["payload"]["chunk_id"] for p in store.scroll_all()} == ids


def test_listing_the_documents_asks_the_index_for_them_all_at_once(docs, store, monkeypatch):
    # En local, cada página vuelve a ordenar todo el índice.
    (docs / "a.md").write_text("".join(f"# {i}\n\ntexto\n\n" for i in range(600)), encoding="utf-8")
    run(docs, store)
    pages, scroll = [], store.client.scroll
    monkeypatch.setattr(store.client, "scroll", lambda *a, **k: (pages.append(1), scroll(*a, **k))[1])

    assert sum(d["chunks"] for d in store.list_documents().values()) == 601
    assert len(pages) == 1
