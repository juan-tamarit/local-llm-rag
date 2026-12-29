"""La orden `preguntar`: índice real en carpeta temporal; embedder y generador simulados."""
import os
import subprocess
import sys

import pytest

from src import cli
from src.embeddings import embedder as embedder_module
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
    monkeypatch.setattr(embedder_module, "Embedder", FakeEmbedder)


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


@pytest.mark.parametrize("args, mode", [([], "CONSULTANT"), (["--modo", "programador"], "PROGRAMMER")])
def test_mode_is_chosen(index, monkeypatch, args, mode):
    llm = use_generator(monkeypatch, "Vale [S1].")

    ask(index, "¿Qué k usa?", *args)

    assert f"Mode: {mode}" in llm.messages[0]["content"]


def test_fragments_are_shown_without_importing_the_generator(index):
    # En un proceso aparte: en este ya están importados el generador y la orden.
    script = """
import sys
from src import cli
from src.embeddings import embedder
from tests.test_cli import FakeEmbedder

embedder.Embedder = FakeEmbedder
cli.main(sys.argv[1:])
generator = {f"src.generation.{name}" for name in ("engine", "pipeline", "ollama", "llm")}
assert not generator & set(sys.modules), generator & set(sys.modules)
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
