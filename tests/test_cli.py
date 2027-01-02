"""La orden `preguntar`: índice real en carpeta temporal; embedder y generador simulados."""
import _thread
import io
import os
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from src import cli
from src.embeddings.vector_store import VectorStore
from src.generation.base import GenerationConfig
from src.model_paths import ROOT
from src.processing.base import Chunk, ChunkMetadata

VECTOR = [1.0] + [0.0] * 383


class FakeEmbedder:
    def embed_queries(self, query):
        return [VECTOR]


class FakeLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.messages = None
        self.truncated = False

    def generate_stream(self, messages, max_new_tokens):
        self.messages = messages
        yield from self.pieces


class WordCounter:
    def count(self, text):
        return len(text.split())

    def count_messages(self, messages):
        return sum(self.count(m["content"]) for m in messages)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    # El módulo entero: importar el de verdad carga torch.
    monkeypatch.setitem(sys.modules, "src.embeddings.embedder", SimpleNamespace(Embedder=FakeEmbedder))


@pytest.fixture
def index(tmp_path):
    folder = tmp_path / "index"
    store = VectorStore(persist_dir=str(folder))
    chunk = Chunk("c1", "d1", "La fusión usa k igual a 60.", "docs/fusión.md", "documentation",
                  metadata=ChunkMetadata(format="md", start_line=3, end_line=7))
    store.add_chunks([chunk], [VECTOR])
    store.close()
    return folder


def use_generator(monkeypatch, *pieces):
    from src.generation import engine

    llm = FakeLLM(pieces)
    monkeypatch.setattr(engine, "load_generator", lambda: (llm, WordCounter(), GenerationConfig()))
    return llm


def ask(index, *args):
    cli.main([*args, "--index-dir", str(index)])


def error_of(index, *args):
    with pytest.raises(SystemExit) as exit_info:
        ask(index, *args)
    return str(exit_info.value.code)


def test_answer_is_streamed_and_followed_by_the_cited_sources(index, monkeypatch, capsys):
    use_generator(monkeypatch, "Vale ", "60 [S1].")

    ask(index, "¿Qué", "k", "usa?")

    assert capsys.readouterr().out == "Vale 60 [S1].\n\nFuentes:\n[S1] docs/fusión.md, líneas 3-7\n"


def test_answer_without_citations_is_warned(index, monkeypatch, capsys):
    use_generator(monkeypatch, "Vale 60.")

    ask(index, "¿Qué k usa?")

    out = capsys.readouterr().out
    assert "Aviso: la respuesta no cita ninguna fuente" in out
    assert "Fuentes:" not in out


@pytest.mark.parametrize("truncated", [True, False])
def test_answer_cut_at_the_length_limit_is_warned(index, monkeypatch, capsys, truncated):
    use_generator(monkeypatch, "Vale 60 [S1].").truncated = truncated

    ask(index, "¿Qué k usa?")

    out, err = capsys.readouterr()
    assert out == "Vale 60 [S1].\n\nFuentes:\n[S1] docs/fusión.md, líneas 3-7\n"
    assert ("la respuesta está incompleta" in err and "`respuesta`" in err) == truncated


@pytest.mark.parametrize("args, mode", [([], "CONSULTANT"), (["--modo", "programador"], "PROGRAMMER")])
def test_mode_is_chosen(index, monkeypatch, args, mode):
    llm = use_generator(monkeypatch, "Vale [S1].")

    ask(index, "¿Qué k usa?", *args)

    assert f"Mode: {mode}" in llm.messages[0]["content"]


def test_fragments_are_shown_without_importing_the_generator(index):
    # En un proceso aparte: en este ya están importados el generador y la orden.
    script = """
import sys
from types import SimpleNamespace
from src import cli
from tests.test_cli import FakeEmbedder

sys.modules["src.embeddings.embedder"] = SimpleNamespace(Embedder=FakeEmbedder)
cli.main(sys.argv[1:])
generator = {f"src.generation.{name}" for name in ("engine", "pipeline", "ollama", "llm")}
assert not generator & set(sys.modules), generator & set(sys.modules)
assert "torch" not in sys.modules
"""
    run = subprocess.run(
        [sys.executable, "-c", script, "¿Qué k usa?", "--fragmentos", "--index-dir", str(index)],
        cwd=ROOT, capture_output=True, encoding="utf-8",
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout == "[1] docs/fusión.md, líneas 3-7\nLa fusión usa k igual a 60.\n\n"


def test_missing_index_is_explained_and_not_created(tmp_path):
    folder = tmp_path / "no-existe"

    message = error_of(folder, "hola")

    assert "No hay índice" in message and "scripts.ingest" in message
    assert not folder.exists()


def test_empty_index_is_explained(tmp_path):
    VectorStore(persist_dir=str(tmp_path)).close()

    message = error_of(tmp_path, "hola")

    assert "vacío" in message and "scripts.ingest" in message


def test_index_in_use_is_explained(index):
    owner = VectorStore(persist_dir=str(index))
    try:
        message = error_of(index, "hola")
    finally:
        owner.close()

    assert "Otro proceso está usando el índice" in message


def test_generator_failure_is_explained(index, monkeypatch):
    from src.generation import engine

    def fail():
        raise RuntimeError("Ollama no responde.")

    monkeypatch.setattr(engine, "load_generator", fail)

    assert error_of(index, "hola") == "Error: Ollama no responde."


def test_empty_question_is_rejected_before_opening_the_index(tmp_path):
    assert "vacía" in error_of(tmp_path / "no-existe", "  ")


def test_redirected_output_is_utf8_from_any_folder(tmp_path):
    run = subprocess.run(
        [sys.executable, "-m", "src.cli", "hola", "--index-dir", "sin-índice"],
        cwd=tmp_path, capture_output=True,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")},
    )

    assert run.returncode == 1
    assert "No hay índice" in run.stderr.decode("utf-8")


@pytest.fixture
def closed(monkeypatch):
    """Cuenta los cierres del índice."""
    calls = []
    close = VectorStore.close

    def spy(store):
        calls.append(store)
        close(store)

    monkeypatch.setattr(VectorStore, "close", spy)
    return calls


def test_index_is_closed_after_answering(index, monkeypatch, closed):
    use_generator(monkeypatch, "Vale [S1].")

    ask(index, "¿Qué k usa?")

    assert len(closed) == 1


def test_empty_index_is_closed(tmp_path, closed):
    VectorStore(persist_dir=str(tmp_path)).close()
    closed.clear()

    error_of(tmp_path, "hola")

    assert len(closed) == 1


@pytest.mark.parametrize("failure, message", [
    (KeyboardInterrupt(), "Cancelado."),
    (RuntimeError("Respuesta incompleta."), "Error: Respuesta incompleta."),
])
def test_interrupted_answer_ends_its_line_and_closes_the_index(
        index, monkeypatch, capsys, closed, failure, message):
    def pieces():
        yield "Vale"
        raise failure

    llm = use_generator(monkeypatch)
    llm.pieces = pieces()

    assert error_of(index, "hola") == message
    assert capsys.readouterr().out == "Vale\n"
    assert len(closed) == 1


def test_ctrl_c_is_attended_while_the_model_has_not_answered(index, monkeypatch):
    release = threading.Event()

    def silent():
        threading.Timer(0.5, _thread.interrupt_main).start()
        release.wait(20)
        yield "tarde"

    llm = use_generator(monkeypatch)
    llm.pieces = silent()
    start = time.monotonic()
    try:
        assert error_of(index, "hola") == "Cancelado."
    finally:
        release.set()

    assert time.monotonic() - start < 10


def test_each_piece_is_shown_before_the_next_one_arrives(index, monkeypatch):
    output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", output)
    first_shown = threading.Event()
    shown_in_time = []

    def pieces():
        yield "Primero "
        deadline = time.monotonic() + 5
        while b"Primero" not in output.buffer.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
        shown_in_time.append(b"Primero" in output.buffer.getvalue())
        yield "segundo [S1]."

    llm = use_generator(monkeypatch)
    llm.pieces = pieces()

    ask(index, "hola")

    assert shown_in_time == [True]


@pytest.mark.parametrize("failure", [
    PermissionError(13, "Permission denied"), OSError(28, "No space left on device"),
    MemoryError(), sqlite3.OperationalError("database is locked"),
])
def test_healthy_index_that_cannot_be_read_is_not_said_to_be_damaged(
        index, monkeypatch, closed, failure):
    def fail(self):
        raise failure

    monkeypatch.setattr(VectorStore, "count", fail)

    message = error_of(index, "hola")

    assert "permiso" in message and repr(failure) in message
    assert "Borra" not in message and "dañado" not in message
    assert len(closed) == 1


@pytest.mark.parametrize("damage", ["storage", "meta", "dimension"])
def test_damaged_or_foreign_index_says_what_to_do(index, damage):
    if damage == "storage":
        next(index.glob("collection/*/storage.sqlite")).write_bytes(b"roto" * 100)
    elif damage == "meta":
        (index / "meta.json").write_text("{}", encoding="utf-8")
    else:
        other = index.parent / "otro"
        VectorStore(persist_dir=str(other), vector_size=4).close()
        index = other

    first = error_of(index, "hola")

    assert "dañado o se creó con otro modelo" in first and "scripts.ingest" in first
    assert f'--index-dir "{index.resolve()}"' in first
    # Sin cerrar tras el fallo, la segunda vez diría que está en uso.
    if damage == "dimension":
        with pytest.raises(ValueError) as kept:
            VectorStore(persist_dir=str(index))
        assert "dimensión" in str(kept.value)
        assert error_of(index, "hola") == first


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "proyecto"
    folder.mkdir()
    (folder / "fusion.py").write_text("def fusionar(k=60):\n    return k\n", encoding="utf-8")
    return folder


def test_sources_tell_the_project_apart_from_the_manuals(index, project, monkeypatch, capsys):
    llm = use_generator(monkeypatch, "Vale [S1] [S2].")

    ask(index, "fusionar", "--proyecto", str(project))

    out = capsys.readouterr().out
    assert "[S1] proyecto: fusion.py, líneas 1-2\n[S2] manual: docs/fusión.md, líneas 3-7\n" in out
    prompt = llm.messages[-1]["content"]
    assert prompt.count("Origin: current code of the user's project") == 1


@pytest.mark.parametrize("empty", [False, True], ids=["sin índice", "índice vacío"])
def test_project_works_without_manuals_and_without_the_embedder(
        tmp_path, project, monkeypatch, capsys, empty):
    monkeypatch.setitem(sys.modules, "src.embeddings.embedder", None)  # importarlo fallaría
    folder = tmp_path / "manuales"
    if empty:
        VectorStore(persist_dir=str(folder)).close()
    use_generator(monkeypatch, "Vale [S1].")

    ask(folder, "fusionar", "--proyecto", str(project))

    out, err = capsys.readouterr()
    assert "[S1] proyecto: fusion.py" in out
    assert "sin manuales" in err and "nada relacionado" not in err
    assert folder.exists() == empty


def test_file_without_project_means_the_current_folder(index, project, monkeypatch, capsys):
    monkeypatch.chdir(project)

    ask(index, "¿Qué?", "--archivo", "fusion.py", "--fragmentos")

    assert "proyecto: fusion.py, líneas 1-2" in capsys.readouterr().out


def test_project_code_is_not_saved_in_the_index(index, project, monkeypatch):
    use_generator(monkeypatch, "Vale [S1].")

    ask(index, "fusionar", "--proyecto", str(project))

    store = VectorStore(persist_dir=str(index))
    try:
        assert store.count() == 1
    finally:
        store.close()


def test_question_that_finds_nothing_in_the_project_is_warned(index, project, monkeypatch, capsys):
    use_generator(monkeypatch, "Vale [S1].")

    ask(index, "berenjena", "--proyecto", str(project))

    assert "nada relacionado" in capsys.readouterr().err


def test_secret_file_is_refused_before_anything_is_loaded(tmp_path, project):
    (project / ".env").write_text("CLAVE=1", encoding="utf-8")

    message = error_of(tmp_path / "no-existe", "hola", "--proyecto", str(project),
                       "--archivo", ".env")

    assert "secretos" in message


def test_damaged_manuals_are_not_skipped_when_asking_about_a_project(index, project):
    (index / "meta.json").write_text("{}", encoding="utf-8")

    assert "dañado" in error_of(index, "fusionar", "--proyecto", str(project))


def test_asked_file_that_does_not_reach_the_model_is_warned(index, project, monkeypatch, capsys):
    from src.generation import engine

    tiny = GenerationConfig(max_rag_tokens=3)  # ni la cabecera del fragmento cabe
    monkeypatch.setattr(engine, "load_generator",
                        lambda: (FakeLLM(["Vale."]), WordCounter(), tiny))

    ask(index, "fusionar", "--proyecto", str(project), "--archivo", "fusion.py")

    assert "fusion.py no ha cabido" in capsys.readouterr().err
