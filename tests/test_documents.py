"""Los documentos por la API: índice real en carpeta temporal y embedder simulado."""
import asyncio
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http import models

from src.api import app as api
from src.api import document_names, library, service
from src.embeddings.vector_store import VectorStore
from src.retrieval.hybrid import HybridRetriever
from src.sync import sync_library
from tests.test_cli import VECTOR

LOCAL = "http://127.0.0.1:8000"


class Embedder:
    """Se puede detener antes de un lote para mirar qué pasa a medias."""

    model_name = "intfloat/multilingual-e5-small"
    gate: Event | None = None
    batches: list = []

    def count_tokens(self, text):
        return len(text.split())

    def embed_passages(self, texts):
        Embedder.batches.append(list(texts))
        return [VECTOR for _ in texts]

    def embed_queries(self, query):
        return [VECTOR]


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    Embedder.gate, Embedder.batches = None, []
    monkeypatch.setitem(sys.modules, "src.embeddings.embedder", SimpleNamespace(Embedder=Embedder))


@pytest.fixture
def docs(tmp_path):
    return tmp_path / "biblioteca"


@pytest.fixture
def index(tmp_path):
    return tmp_path / "indice"


def serve(index, docs):
    return TestClient(api.create_app(index, docs), base_url=LOCAL)


@pytest.fixture
def client(index, docs):
    with serve(index, docs) as test_client:
        yield test_client


def put(client, name, content=b"# Titulo\n\nLa berenjena es morada.", **params):
    return client.put(f"/api/documentos/{name}", content=content, params=params)


def listing(client):
    response = client.get("/api/documentos")
    assert response.status_code == 200, response.text
    return {d["archivo"]: d for d in response.json()["documentos"]}


def wait_for(client, name, state):
    deadline = time.monotonic() + 10
    while (found := listing(client).get(name, {})).get("estado") != state:
        assert time.monotonic() < deadline, f"{name}: {found}"
        time.sleep(0.02)
    return found


def found_texts(client, question="berenjena"):
    response = client.post("/api/fragmentos", json={"pregunta": question})
    assert response.status_code == 200, response.text
    return [f["texto"] for f in response.json()["fragmentos"]]


def indexed(client, index):
    """Lo que hay en el índice; hay que cerrar antes el servidor."""
    store = VectorStore(persist_dir=str(index))
    try:
        return {d["source"]: d["chunks"] for d in store.list_documents().values()}
    finally:
        store.close()


def lexical_hits(client, word):
    """Solo BM25: lo que la búsqueda por palabras encuentra."""
    assistant = client.app.state.assistant
    found_texts(client, word)  # pone al día la búsqueda por palabras
    return assistant.on_index(lambda: [r.content for r in assistant._manuals.search_lexical(word)])


def test_the_first_document_creates_the_index_and_is_found_by_words(client, docs, index):
    assert listing(client) == {}
    assert not index.exists()
    for name in ("otro.md", "tercero.md"):  # BM25 no puntúa palabras que están en todo
        assert put(client, name, b"# Nada\n\nSin relacion.").status_code == 202

    response = put(client, "guias/huerta.md")

    assert response.status_code == 202
    assert response.json() == {"archivo": "guias/huerta.md", "estado": "pendiente"}
    found = wait_for(client, "guias/huerta.md", "listo")
    assert found == {"archivo": "guias/huerta.md", "estado": "listo", "bytes": 33, "fragmentos": 1,
                     "motivo": None, "modificable": True}
    assert (docs / "guias" / "huerta.md").read_bytes().endswith(b"morada.")
    assert lexical_hits(client, "berenjena") == ["# Titulo\n\nLa berenjena es morada."]


def test_the_index_is_what_the_ingest_script_would_leave(client, docs, index):
    put(client, "a.md")
    put(client, "b.py", b"def f():\n    return 1\n")
    wait_for(client, "a.md", "listo")
    wait_for(client, "b.py", "listo")
    client.__exit__(None, None, None)
    store = VectorStore(persist_dir=str(index))
    try:
        report = sync_library(docs, store, Embedder())
    finally:
        store.close()

    assert report.unchanged == ["a.md", "b.py"] and not report.removed


def test_replacing_needs_to_be_asked_for(client, docs):
    for name in ("otro.md", "tercero.md"):  # BM25 no puntúa palabras que están en casi todo
        put(client, name, b"# Nada\n\nSin relacion.")
        wait_for(client, name, "listo")
    put(client, "a.md", b"# Vieja\n\nrabano")
    wait_for(client, "a.md", "listo")
    assert lexical_hits(client, "rabano")  # la búsqueda por palabras ya conoce la versión vieja

    response = put(client, "a.md", b"# Nueva\n\npepino")

    assert response.status_code == 409 and "sustituir=true" in response.json()["error"]
    assert b"rabano" in (docs / "a.md").read_bytes()
    assert put(client, "a.md", b"# Nueva\n\npepino", sustituir="true").status_code == 202
    wait_for(client, "a.md", "listo")
    assert lexical_hits(client, "pepino") == ["# Nueva\n\npepino"]
    assert lexical_hits(client, "rabano") == []


def test_a_name_differing_only_in_case_is_not_another_document(client, docs):
    put(client, "Guias/a.md")

    for name in ("Guias/A.md", "guias/b.md"):
        response = put(client, name, sustituir="true")
        assert response.status_code == 409, name
    assert [p.name for p in docs.rglob("*.md")] == ["a.md"]


@pytest.mark.parametrize("name", [
    "%2E%2E/fuera.md", "a/%2E%2E/%2E%2E/fuera.md", "%2E/a.md", "a//b.md", "%2Fetc/a.md",
    "a%5C..%5Cfuera.md", "C%3A/a.md", "a.md%3Aoculto.md", "CON.md", "nul.txt.md", "com1/a.md",
    "LPT%C2%B9.md", "a.md.", "a.md%20", "carpeta./a.md", "carpeta%20/a.md", ".oculta/a.md",
    "node_modules/a.md", "~$a.docx", "a%00.md", "a%3F.md", "a%01.md", "x" * 201 + ".md",
    "manuales/python/a.html", "MANUALES/a.md",
])
def test_names_that_do_not_belong_in_the_library_write_nothing(client, docs, tmp_path, name):
    before = sorted(tmp_path.rglob("*"))

    response = put(client, name)

    assert response.status_code in (400, 403), f"{name}: {response.status_code} {response.text}"
    assert response.json()["error"]
    assert [p for p in sorted(tmp_path.rglob("*")) if p != docs] == before
    assert client.delete(f"/api/documentos/{name}").status_code in (400, 403, 404)


@pytest.mark.parametrize("name", ["a.txt", "a", "a.exe", ".md"])
def test_only_extensions_with_a_reader(client, name):
    response = put(client, name)

    assert response.status_code == 400 and ".md" in response.json()["error"]


def test_a_downloaded_manual_is_not_touched(client, docs):
    folder = docs / "descargas"
    folder.mkdir(parents=True)
    (folder / ".manual-descargado").write_text("a.md", encoding="utf-8")
    (folder / "a.md").write_text("# A\n\nuno", encoding="utf-8")

    assert put(client, "descargas/b.md").status_code == 403
    assert put(client, "descargas/a.md", sustituir="true").status_code == 403
    assert client.delete("/api/documentos/descargas/a.md").status_code == 403
    assert (folder / "a.md").exists() and not (folder / "b.md").exists()
    assert wait_for(client, "descargas/a.md", "listo")["modificable"] is False


@pytest.mark.skipif(os.name != "nt", reason="uniones de Windows")
def test_a_link_that_leaves_the_library_is_not_followed(client, docs, tmp_path):
    outside = tmp_path / "fuera"
    outside.mkdir()
    (outside / "secreto.md").write_text("x", encoding="utf-8")
    docs.mkdir(exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(docs / "enlace"), str(outside)],
                   check=True, capture_output=True)

    assert put(client, "enlace/a.md").status_code == 403
    assert client.delete("/api/documentos/enlace/secreto.md").status_code == 403
    assert [p.name for p in outside.iterdir()] == ["secreto.md"]


def test_a_document_that_is_too_big_is_refused(client, docs, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENT_BYTES", 10)

    assert put(client, "a.md", b"x" * 11).status_code == 413
    assert put(client, "b.md", b"x" * 10).status_code == 202
    assert sorted(p.name for p in docs.iterdir()) == ["b.md"]


def upload_in_pieces(app, messages):
    """Una subida ASGI de la que se decide lo que llega; devuelve el estado de la respuesta."""
    sent = []
    pending = list(messages)

    async def receive():
        return pending.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": "PUT", "path": "/api/documentos/a.md",
             "raw_path": b"/api/documentos/a.md", "query_string": b"sustituir=true",
             "root_path": "", "scheme": "http", "server": ("127.0.0.1", 8000),
             "client": ("127.0.0.1", 5),
             "headers": [(b"host", b"127.0.0.1:8000"), (b"content-length", b"4")]}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"]


def piece(body, more=True):
    return {"type": "http.request", "body": body, "more_body": more}


def test_the_size_is_counted_while_receiving(client, docs, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENT_BYTES", 10)

    status = upload_in_pieces(client.app, [piece(b"x" * 8), piece(b"x" * 8)])

    assert status == 413
    assert list(docs.iterdir()) == []


def test_a_cut_upload_leaves_the_previous_document(client, docs):
    put(client, "a.md", b"entero")

    status = upload_in_pieces(client.app, [piece(b"med"), {"type": "http.disconnect"}])

    assert status == 400
    assert (docs / "a.md").read_bytes() == b"entero"
    assert sorted(p.name for p in docs.iterdir()) == ["a.md"]


def test_leftovers_of_a_cut_upload_are_removed_on_start(index, docs):
    docs.mkdir()
    (docs / ".subida-abc.parcial").write_bytes(b"medio")

    with serve(index, docs):
        pass

    assert list(docs.iterdir()) == []


def test_two_uploads_of_the_same_name_at_once_keep_one_whole(client, docs):
    contents = [bytes([letter]) * 100_000 for letter in b"abcdef"]

    with ThreadPoolExecutor(6) as pool:
        statuses = [r.status_code for r in pool.map(lambda c: put(client, "a.md", c), contents)]

    assert sorted(statuses) == [202, 409, 409, 409, 409, 409]
    assert (docs / "a.md").read_bytes() == contents[statuses.index(202)]
    assert sorted(p.name for p in docs.iterdir()) == ["a.md"]


@pytest.mark.parametrize("name, content, reason", [
    ("vacio.md", b"\n", "No tiene texto"),
    ("roto.pdf", b"esto no es un PDF", "No se ha podido leer"),
    ("roto.docx", b"esto no es un Word", "No se ha podido leer"),
])
def test_an_unusable_document_says_why_also_after_a_restart(index, docs, name, content, reason):
    with serve(index, docs) as client:
        put(client, name, content)
        found = wait_for(client, name, "error")
        assert reason in found["motivo"] and str(docs.parent) not in found["motivo"]
        assert found["fragmentos"] == 0

    with serve(index, docs) as client:
        assert reason in wait_for(client, name, "error")["motivo"]


def test_an_unexpected_failure_while_processing_shows_no_internals(client, monkeypatch):
    def fail(self, texts):
        raise KeyError("interno")

    monkeypatch.setattr(Embedder, "embed_passages", fail)

    put(client, "a.md")

    assert "interno" not in wait_for(client, "a.md", "error")["motivo"]


def long_document(sections=30):
    return "".join(f"# Parte {i}\n\nTexto {i}\n\n" for i in range(sections)).encode()


def hold_processing(monkeypatch, at):
    """Detiene el procesado antes de pedir al hilo del índice la primera tarea que cumpla `at`."""
    reached, release = Event(), Event()
    on_index = service.Assistant.on_index

    def hold(self, task, *args):
        if at(self, task, args):
            reached.set()
            assert release.wait(10)
        return on_index(self, task, *args)

    monkeypatch.setattr(service.Assistant, "on_index", hold)
    return SimpleNamespace(reached=reached, release=release)


def second_batch(assistant, task, args):
    return (task == assistant.embed and args[0][0].startswith("# Parte")
            and "Parte 0" not in args[0][0])


def publishing_the_long_one(assistant, task, args):
    return (getattr(task, "__name__", "") == "_step" and args[0] == "largo.md"
            and args[2] == assistant.add_chunks)


@pytest.fixture
def held(monkeypatch):
    """El procesado de un documento largo se detiene antes de su segundo lote."""
    held = hold_processing(monkeypatch, second_batch)
    yield held
    held.release.set()


def test_questions_are_answered_between_the_batches_of_a_long_document(client, monkeypatch):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")
    Embedder.batches = []
    def slow(self, texts):
        time.sleep(0.2)
        Embedder.batches.append(list(texts))
        return [VECTOR for _ in texts]

    monkeypatch.setattr(Embedder, "embed_passages", slow)
    put(client, "largo.md", long_document(library.BATCH_SIZE * 6))
    deadline = time.monotonic() + 5
    while not Embedder.batches:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert found_texts(client)
    seen = len(Embedder.batches)

    assert seen < 6, "la pregunta ha esperado a todo el documento"
    wait_for(client, "largo.md", "listo")
    assert max(len(batch) for batch in Embedder.batches) <= library.BATCH_SIZE


def test_states_while_processing(client, held):
    put(client, "largo.md", long_document())
    assert held.reached.wait(5)
    put(client, "b.md")

    states = {name: d["estado"] for name, d in listing(client).items()}

    assert states == {"largo.md": "procesando", "b.md": "pendiente"}
    held.release.set()
    wait_for(client, "largo.md", "listo")
    wait_for(client, "b.md", "listo")


@pytest.mark.parametrize("moment", [second_batch, publishing_the_long_one])
def test_removing_a_document_being_processed_leaves_nothing(index, docs, monkeypatch, moment):
    held = hold_processing(monkeypatch, moment)
    with serve(index, docs) as client:
        put(client, "otro.md")
        wait_for(client, "otro.md", "listo")
        put(client, "largo.md", long_document())
        assert held.reached.wait(5)

        response = client.delete("/api/documentos/largo.md")

        assert response.status_code == 200 and response.json() == {"archivo": "largo.md"}
        assert not (docs / "largo.md").exists()
        held.release.set()
        put(client, "ultimo.md")
        wait_for(client, "ultimo.md", "listo")  # el anterior ya ha terminado
        assert sorted(listing(client)) == ["otro.md", "ultimo.md"]

    assert sorted(indexed(client, index)) == ["otro.md", "ultimo.md"]


def test_removing_takes_only_that_document_also_from_word_search(client, docs, index):
    put(client, "a.md", b"# A\n\nrabano")
    put(client, "b.md", b"# B\n\npepino")
    wait_for(client, "a.md", "listo")
    wait_for(client, "b.md", "listo")

    assert client.delete("/api/documentos/a.md").status_code == 200

    assert found_texts(client) == ["# B\n\npepino"]
    assert lexical_hits(client, "rabano") == []
    assert [p.name for p in docs.iterdir()] == ["b.md"]
    assert client.delete("/api/documentos/a.md").status_code == 404
    assert client.delete("/api/documentos/B.md").status_code == 404
    assert client.delete("/api/documentos/b.md").status_code == 200  # el último
    assert listing(client) == {}
    response = client.post("/api/fragmentos", json={"pregunta": "pepino"})
    assert response.status_code == 503 and "vacío" in response.json()["error"]


def test_the_old_entry_of_a_file_renamed_only_in_case_can_be_removed(client, docs):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")
    (docs / "a.md").rename(docs / "A.md")
    wait_for(client, "A.md", "listo")

    assert client.delete("/api/documentos/a.md").status_code == 200

    assert (docs / "A.md").exists() and list(listing(client)) == ["A.md"]


def test_a_file_deleted_by_hand_is_listed_until_it_is_removed(client, docs):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")
    (docs / "a.md").unlink()

    found = listing(client)["a.md"]

    assert found["estado"] == "error" and found["fragmentos"] == 1 and found["bytes"] is None
    assert "ya no está" in found["motivo"]
    assert client.delete("/api/documentos/a.md").status_code == 200
    assert listing(client) == {}


def embedded(text):
    return any(text in found for batch in Embedder.batches for found in batch)


def test_pending_work_is_finished_after_a_restart(index, docs, held):
    with serve(index, docs) as client:
        put(client, "largo.md", long_document())
        put(client, "b.md")
        assert held.reached.wait(5)
        documents = client.app.state.library
        closing = Thread(target=documents.close)
        closing.start()
        deadline = time.monotonic() + 5
        while not documents._closing:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        held.release.set()
        closing.join(10)
        assert not closing.is_alive()
        assert not embedded("Parte 29") and not embedded("berenjena")

    with serve(index, docs) as client:
        deadline = time.monotonic() + 10
        while not (embedded("Parte 29") and embedded("berenjena")):
            assert time.monotonic() < deadline, "no se ha retomado sin que nadie pregunte"
            time.sleep(0.02)
        wait_for(client, "largo.md", "listo")
        wait_for(client, "b.md", "listo")


def test_a_busy_index_keeps_the_file_and_does_not_delete_it(client, docs, index):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")
    client.app.state.assistant.on_index(client.app.state.assistant._close_index)
    other = VectorStore(persist_dir=str(index))  # la terminal, por ejemplo
    try:
        assert client.delete("/api/documentos/a.md").status_code == 503
        assert (docs / "a.md").exists()
        assert client.get("/api/documentos").status_code == 503
        assert put(client, "b.md").status_code == 202
    finally:
        other.close()

    wait_for(client, "b.md", "listo")


@pytest.mark.parametrize("headers", [
    {"Origin": "http://atacante.example"}, {"Sec-Fetch-Site": "cross-site"},
    {"Host": "atacante.example"},
])
def test_another_page_cannot_change_the_library(client, docs, headers):
    put(client, "a.md")

    assert client.put("/api/documentos/b.md", content=b"x", headers=headers).status_code == 403
    assert client.delete("/api/documentos/a.md", headers=headers).status_code == 403
    preflight = client.options("/api/documentos/a.md", headers={
        "Origin": "http://atacante.example", "Access-Control-Request-Method": "PUT"})
    assert "access-control-allow-origin" not in preflight.headers
    # Lo único que una página ajena envía sin preguntar antes es un POST (o un GET).
    assert client.post("/api/documentos/b.md", files={"f": ("b.md", b"x")}).status_code == 415
    assert [p.name for p in docs.iterdir()] == ["a.md"]


def test_other_routes_keep_their_size_limit(client):
    response = client.post("/api/preguntar", json={"pregunta": "k" * api.MAX_BODY_BYTES})

    assert response.status_code == 413


@pytest.fixture
def walks(monkeypatch):
    """Cada vez que se leen del índice todos los documentos."""
    found = []
    list_documents = VectorStore.list_documents
    monkeypatch.setattr(VectorStore, "list_documents",
                        lambda store: (found.append(1), list_documents(store))[1])
    return found


def fragments_listed(client):
    return {name: d["fragmentos"] for name, d in listing(client).items() if d["fragmentos"]}


def test_the_index_is_walked_once_however_often_it_is_listed(index, docs, walks):
    with serve(index, docs) as client:
        put(client, "a.md")
        put(client, "b.md")
        wait_for(client, "a.md", "listo")
        wait_for(client, "b.md", "listo")

    with serve(index, docs) as client:
        client.app.state.assistant.on_index(lambda: None)  # el arranque ya ha soltado el índice
        walks.clear()
        for _ in range(3):
            assert fragments_listed(client) == {"a.md": 1, "b.md": 1}
        put(client, "c.md")
        put(client, "a.md", long_document(3), sustituir="true")
        wait_for(client, "c.md", "listo")
        wait_for(client, "a.md", "listo")
        assert fragments_listed(client) == {"a.md": 3, "b.md": 1, "c.md": 1}
        assert client.delete("/api/documentos/b.md").status_code == 200
        listed = fragments_listed(client)
        assert len(walks) == 1

    assert listed == indexed(client, index) == {"a.md": 3, "c.md": 1}


def test_a_write_that_fails_halfway_leaves_the_list_true(index, docs, monkeypatch, walks):
    add_chunks = VectorStore.add_chunks

    def half(store, chunks, vectors, payload=None):
        add_chunks(store, chunks[:1], vectors[:1], payload)
        raise OSError("disco lleno")

    with serve(index, docs) as client:
        put(client, "a.md")
        wait_for(client, "a.md", "listo")
        monkeypatch.setattr(VectorStore, "add_chunks", half)
        put(client, "a.md", long_document(3), sustituir="true")

        found = wait_for(client, "a.md", "error")

        assert found["fragmentos"] == 0

    assert indexed(client, index) == {}


def test_the_list_is_read_again_after_releasing_the_index(client, index, held):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")
    put(client, "largo.md", long_document())  # detiene el procesado mientras se mira
    assert held.reached.wait(5)
    assistant = client.app.state.assistant
    assistant.on_index(assistant._close_index)
    other = VectorStore(persist_dir=str(index))
    try:
        for document_id in list(other.list_documents()):
            other.delete_by_document(document_id)
    finally:
        other.close()

    assert listing(client)["a.md"]["fragmentos"] == 0


@pytest.fixture
def endless_reading(monkeypatch):
    """La lectura de `largo.md` no acaba, como la de un documento enorme."""
    reading, stopped, release = Event(), Event(), Event()
    split = library.split_document

    def slow(pipeline, path):
        if path.name == "largo.md":
            reading.set()
            try:
                while not release.is_set():  # código Python, como los lectores: se puede cortar
                    time.sleep(0.01)
            finally:
                stopped.set()
        return split(pipeline, path)

    monkeypatch.setattr(library, "split_document", slow)
    yield SimpleNamespace(reached=reading, stopped=stopped)
    release.set()


def test_removing_a_document_being_read_does_not_hold_the_queue(client, endless_reading):
    put(client, "largo.md")
    assert endless_reading.reached.wait(5)

    assert client.delete("/api/documentos/largo.md").status_code == 200
    put(client, "b.md")

    wait_for(client, "b.md", "listo")
    assert endless_reading.stopped.is_set(), "lo quitado se sigue leyendo"


def test_closing_does_not_wait_for_a_document_being_read(index, docs, endless_reading):
    client = serve(index, docs)
    client.__enter__()
    put(client, "largo.md")
    assert endless_reading.reached.wait(5)
    closing = Thread(target=client.__exit__, args=(None, None, None), daemon=True)

    closing.start()
    closing.join(10)

    assert not closing.is_alive()
    assert endless_reading.stopped.is_set()


windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows no deja tocar un archivo abierto")


@windows_only
def test_a_file_open_elsewhere_is_not_removed_and_stays_searchable(client, docs):
    put(client, "a.md")
    wait_for(client, "a.md", "listo")

    with open(docs / "a.md", "rb"):
        response = client.delete("/api/documentos/a.md")

    assert response.status_code == 409 and "abierto en otro programa" in response.json()["error"]
    client.app.state.library._worker.submit(lambda: None).result(10)  # sin pedir la lista
    assert found_texts(client) == ["# Titulo\n\nLa berenjena es morada."]


@windows_only
def test_a_file_open_elsewhere_is_not_replaced(client, docs):
    put(client, "a.md", b"viejo")
    wait_for(client, "a.md", "listo")

    with open(docs / "a.md", "rb"):
        response = put(client, "a.md", b"nuevo", sustituir="true")

    assert response.status_code == 409 and "abierto en otro programa" in response.json()["error"]
    assert (docs / "a.md").read_bytes() == b"viejo"


def test_a_model_that_does_not_load_leaves_the_document_pending(client, monkeypatch):
    tried, working = Event(), Event()

    def load(self):
        tried.set()
        if not working.is_set():
            raise OSError("sin conexión")

    monkeypatch.setattr(Embedder, "__init__", load)
    put(client, "a.md")
    assert tried.wait(5)

    deadline = time.monotonic() + 10
    while not (found := listing(client)["a.md"])["motivo"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert found["estado"] in ("pendiente", "procesando") and "modelo" in found["motivo"]
    working.set()

    wait_for(client, "a.md", "listo")


@windows_only
def test_a_leftover_that_cannot_be_deleted_does_not_stop_the_pending_work(index, docs):
    docs.mkdir()
    (docs / ".subida-abc.parcial").write_bytes(b"medio")
    (docs / "a.md").write_text("# A\n\nberenjena", encoding="utf-8")

    with open(docs / ".subida-abc.parcial", "rb"), serve(index, docs):
        deadline = time.monotonic() + 10
        while not embedded("berenjena"):
            assert time.monotonic() < deadline, "no se ha retomado sin que nadie pregunte"
            time.sleep(0.02)


def test_an_empty_upload_does_not_replace_the_document(client, docs):
    put(client, "a.md", b"entero")

    response = put(client, "a.md", b"", sustituir="true")

    assert response.status_code == 400 and "vacío" in response.json()["error"]
    assert (docs / "a.md").read_bytes() == b"entero"
    assert sorted(p.name for p in docs.iterdir()) == ["a.md"]


def test_a_manual_whose_file_is_gone_can_be_removed(client, docs):
    folder = docs / "manuales"
    folder.mkdir(parents=True)
    (folder / "a.md").write_text("# A\n\nuno", encoding="utf-8")
    assert wait_for(client, "manuales/a.md", "listo")["modificable"] is False
    (folder / "a.md").unlink()

    assert listing(client)["manuales/a.md"]["modificable"] is True
    assert client.delete("/api/documentos/manuales/a.md").status_code == 200


def test_a_name_the_api_does_not_accept_is_not_offered_for_changes(client, docs, monkeypatch):
    # Más de 200 caracteres no caben en la ruta temporal de Windows: se baja el límite.
    monkeypatch.setattr(document_names, "MAX_NAME_LENGTH", 3)
    name = "largo.md"
    docs.mkdir(exist_ok=True)
    (docs / name).write_text("# A\n\nuno", encoding="utf-8")

    assert wait_for(client, name, "listo")["modificable"] is False
    assert client.delete(f"/api/documentos/{name}").status_code == 400
    (docs / name).unlink()
    found = listing(client)[name]
    assert found["modificable"] is False and "scripts.ingest" in found["motivo"]


def test_without_documents_the_api_does_not_advise_the_ingest_script(client):
    response = client.post("/api/fragmentos", json={"pregunta": "berenjena"})

    assert response.status_code == 503
    assert "/api/documentos" in response.json()["error"]
    assert "scripts.ingest" not in response.json()["error"]


@pytest.fixture
def temporary(tmp_path, monkeypatch):
    """Una carpeta temporal propia: la de Windows es de todo el equipo."""
    folder = tmp_path / "temporal"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def pdf(**options):
    document = pymupdf.open()
    for number in range(3):
        document.new_page().insert_text((72, 72), f"pagina {number}")
    return document.tobytes(**options)


def test_a_protected_pdf_leaves_no_copy_behind(client, temporary):
    put(client, "a.pdf", pdf(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="clave"))

    wait_for(client, "a.pdf", "error")
    put(client, "b.md")
    wait_for(client, "b.md", "listo")  # el anterior ya ha terminado

    assert list(temporary.iterdir()) == []


def test_a_pdf_removed_while_being_read_leaves_no_copy_behind(client, temporary, monkeypatch):
    reading = Event()

    def endless(page, *args, **options):
        reading.set()
        while True:
            time.sleep(0.01)

    monkeypatch.setattr(pymupdf.Page, "get_text", endless)
    put(client, "a.pdf", pdf())
    assert reading.wait(5)

    assert client.delete("/api/documentos/a.pdf").status_code == 200
    put(client, "b.md")
    wait_for(client, "b.md", "listo")

    assert list(temporary.iterdir()) == []


def versions(word, sections=6):
    return "".join(f"# Parte {i}\n\n{word} {i}\n\n" for i in range(sections)).encode()


def nth_step(operation, number=1, name="largo.md"):
    """El momento antes de la tanda `number` de `operation` en un documento."""
    seen = []

    def at(assistant, task, args):
        if (getattr(task, "__name__", "") == "_step" and args[0] == name
                and args[2] == getattr(assistant, operation)):
            seen.append(1)
            return len(seen) == number
        return False

    return at


@pytest.fixture
def small_batches(monkeypatch):
    monkeypatch.setattr(library, "WRITE_BATCH", 2)


def with_old_version(client):
    put(client, "otro.md")
    put(client, "largo.md", versions("Vieja"))
    wait_for(client, "otro.md", "listo")
    wait_for(client, "largo.md", "listo")


def only_the_other_is_found(client):
    assert found_texts(client) == ["# Titulo\n\nLa berenjena es morada."]
    assert lexical_hits(client, "Vieja") == lexical_hits(client, "Nueva") == []


def test_a_document_half_published_is_not_found_in_any_version(client, monkeypatch, small_batches):
    refreshes = []
    refresh = HybridRetriever.refresh
    monkeypatch.setattr(HybridRetriever, "refresh",
                        lambda self: (refreshes.append(1), refresh(self))[1])
    with_old_version(client)
    held = hold_processing(monkeypatch, nth_step("add_chunks", 2))
    put(client, "largo.md", versions("Nueva"), sustituir="true")
    assert held.reached.wait(5)

    found = listing(client)["largo.md"]
    assert found["estado"] == "procesando" and found["fragmentos"] == 0
    only_the_other_is_found(client)
    refreshes.clear()
    only_the_other_is_found(client)
    assert not refreshes, "la búsqueda por palabras se rehace en cada pregunta"

    held.release.set()
    assert wait_for(client, "largo.md", "listo")["fragmentos"] == 6
    assert len(lexical_hits(client, "Nueva")) == 6 and lexical_hits(client, "Vieja") == []
    assert len(found_texts(client)) > 1


def test_removing_between_two_batches_leaves_nothing(index, docs, monkeypatch, small_batches):
    held = hold_processing(monkeypatch, nth_step("add_chunks", 2))
    with serve(index, docs) as client:
        put(client, "otro.md")
        put(client, "largo.md", versions("Nueva"))
        assert held.reached.wait(5)

        assert client.delete("/api/documentos/largo.md").status_code == 200
        held.release.set()
        put(client, "ultimo.md")
        wait_for(client, "ultimo.md", "listo")

    assert indexed(client, index) == {"otro.md": 1, "ultimo.md": 1}


def test_replacing_between_two_batches_keeps_only_the_last(index, docs, monkeypatch, small_batches):
    held = hold_processing(monkeypatch, nth_step("add_chunks", 2))
    with serve(index, docs) as client:
        put(client, "largo.md", versions("Vieja"))
        assert held.reached.wait(5)

        put(client, "largo.md", versions("Nueva", 3), sustituir="true")
        held.release.set()
        assert wait_for(client, "largo.md", "listo")["fragmentos"] == 3
        assert all("Nueva" in text for text in found_texts(client))

    assert indexed(client, index) == {"largo.md": 3}


def close_while_held(client, held):
    documents = client.app.state.library
    closing = Thread(target=documents.close)
    closing.start()
    deadline = time.monotonic() + 5
    while not documents._closing:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    held.release.set()
    closing.join(10)
    assert not closing.is_alive()


def first_step(assistant, task, args):
    """Antes de que el reprocesado toque el documento largo."""
    return getattr(task, "__name__", "") == "_step" and args[0] == "largo.md"


def test_a_server_closed_between_two_batches_does_not_take_them_as_good(
        index, docs, monkeypatch, small_batches):
    """Deja en el índice lo mismo que matar el servidor."""
    held = hold_processing(monkeypatch, nth_step("add_chunks", 2))
    with serve(index, docs) as client:
        put(client, "otro.md")
        wait_for(client, "otro.md", "listo")
        put(client, "largo.md", versions("Nueva"))
        assert held.reached.wait(5)
        close_while_held(client, held)
    assert indexed(client, index) == {"otro.md": 1, "largo.md": 2}

    held = hold_processing(monkeypatch, first_step)
    with serve(index, docs) as client:
        assert held.reached.wait(5)
        only_the_other_is_found(client)
        held.release.set()
        assert wait_for(client, "largo.md", "listo")["fragmentos"] == 6


def test_a_big_removal_is_finished_in_the_background_also_after_a_restart(
        index, docs, monkeypatch, small_batches):
    with serve(index, docs) as client:
        with_old_version(client)
        held = hold_processing(monkeypatch, nth_step("delete_points"))

        assert client.delete("/api/documentos/largo.md").status_code == 200

        assert held.reached.wait(5)
        assert list(listing(client)) == ["otro.md"]
        only_the_other_is_found(client)
        assert client.delete("/api/documentos/largo.md").status_code == 404
        close_while_held(client, held)
    assert indexed(client, index) == {"otro.md": 1, "largo.md": 4}

    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "src.embeddings.embedder", SimpleNamespace(Embedder=Embedder))
    monkeypatch.setattr(library, "WRITE_BATCH", 2)
    with serve(index, docs) as client:
        assert list(listing(client)) == ["otro.md"]
        put(client, "ultimo.md")
        wait_for(client, "ultimo.md", "listo")  # el borrado, que iba delante, ha terminado
    assert indexed(client, index) == {"otro.md": 1, "ultimo.md": 1}


def test_a_later_batch_that_fails_leaves_no_half_document(index, docs, monkeypatch, small_batches):
    add_chunks, writes = VectorStore.add_chunks, []

    def second_fails(store, chunks, vectors, payload=None):
        writes.append(1)
        if len(writes) == 2:
            raise OSError("disco lleno")
        return add_chunks(store, chunks, vectors, payload)

    monkeypatch.setattr(VectorStore, "add_chunks", second_fails)
    with serve(index, docs) as client:
        put(client, "largo.md", versions("Nueva"))
        assert wait_for(client, "largo.md", "error")["fragmentos"] == 0

    assert indexed(client, index) == {}


def test_a_file_that_does_not_let_itself_be_read_is_retried(client, docs, monkeypatch):
    copyfile, refused = library.shutil.copyfile, Event()

    def once(source, target):
        if not refused.is_set():
            refused.set()
            raise PermissionError(13, "abierto en otro programa")
        return copyfile(source, target)

    monkeypatch.setattr(library.shutil, "copyfile", once)
    docs.mkdir(exist_ok=True)
    (docs / "a.md").write_text("# A\n\nuno", encoding="utf-8")  # la lista anota su huella

    wait_for(client, "a.md", "listo")
    assert refused.is_set()



@windows_only
def test_what_is_inside_a_linked_folder_is_not_offered_for_changes(client, docs, tmp_path):
    outside = tmp_path / "fuera"
    outside.mkdir()
    (outside / "dentro.md").write_text("# A\n\nuno", encoding="utf-8")
    put(client, "suelto.md")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(docs / "enlace"), str(outside)],
                   check=True, capture_output=True)

    assert wait_for(client, "enlace/dentro.md", "listo")["modificable"] is False
    assert listing(client)["suelto.md"]["modificable"] is True


def test_a_removal_that_the_index_rejects_leaves_the_document_searchable(client, monkeypatch):
    put(client, "a.md", long_document(3))
    wait_for(client, "a.md", "listo")
    delete_points, refused = VectorStore.delete_points, Event()

    def halfway(store, ids):
        if not refused.is_set():
            refused.set()
            delete_points(store, ids[:1])
            raise OSError("disco lleno")
        delete_points(store, ids)

    monkeypatch.setattr(VectorStore, "delete_points", halfway)

    response = client.delete("/api/documentos/a.md")

    assert response.status_code == 503 and "disco lleno" in response.json()["error"]
    client.app.state.library._worker.submit(lambda: None).result(10)  # sin pedir la lista
    assert len(found_texts(client)) == 3


@pytest.fixture
def crowded(index):
    """Un índice donde los fragmentos ocultos son los más parecidos a la pregunta."""
    store = VectorStore(persist_dir=str(index))
    far = [0.0, 1.0] + VECTOR[2:]
    store.client.upsert(store.collection_name, points=[
        models.PointStruct(id=number, vector=far if number == 0 else VECTOR,
                           payload={"document_id": "entero" if number == 0 else "a_medias"})
        for number in range(30)])
    store.hidden = {"a_medias": 29}
    yield store
    store.close()


def test_a_search_asks_for_more_when_hidden_fragments_come_first(crowded):
    assert [hit["id"] for hit in crowded.search(VECTOR, limit=5)] == [0]


def test_hidden_fragments_are_not_counted(crowded):
    assert crowded.count() == 1
