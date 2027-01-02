"""La API local: índice real en carpeta temporal; embedder y generador simulados."""
import asyncio
import json
import socket
import sys
import time
from functools import partial
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import model_choice
from src.api import app as api
from src.api import library
from src.embeddings.vector_store import VectorStore
from src import project as project_reading
from src.generation import engine, ollama
from src.generation.base import GenerationConfig
from src.generation.ollama import OllamaLLM
from tests.test_cancellation import SilentOllama
from tests.test_cli import FakeEmbedder, WordCounter, index, project  # noqa: F401 (fixtures)

LOCAL = "http://127.0.0.1:8000"


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    monkeypatch.setitem(sys.modules, "src.embeddings.embedder", SimpleNamespace(Embedder=FakeEmbedder))


@pytest.fixture(autouse=True)
def empty_library(monkeypatch, tmp_path):
    # La biblioteca de verdad no se toca desde las pruebas.
    monkeypatch.setattr(library, "DEFAULT_DOCS_DIR", tmp_path / "biblioteca")


class FakeLLM:
    """Contesta "Sobre <pregunta> [S1]." salvo que se le dé otra cosa que hacer."""

    def __init__(self, behaviour=None):
        self.behaviour = behaviour
        self.asked = []
        self.truncated = False

    def generate_stream(self, messages, max_new_tokens, cancel=None):
        self.asked.append(messages)
        question = messages[-1]["content"].split("<question>\n")[1].split("\n")[0]
        if self.behaviour:
            yield from self.behaviour(question)
        else:
            yield from ["Sobre ", question, " [S1]."]


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(engine, "load_generator", lambda: (fake, WordCounter(), GenerationConfig()))
    return fake


@pytest.fixture
def client(index):  # noqa: F811
    with TestClient(api.create_app(index), base_url=LOCAL) as test_client:
        yield test_client


def events(text):
    found = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n")
        found.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


def ask(client, **body):
    response = client.post("/api/preguntar", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return events(response.text)


SOURCE = {"ref": "S1", "archivo": "docs/fusión.md", "linea_inicial": 3, "linea_final": 7,
          "origen": "manual"}


def test_the_answer_arrives_by_pieces_and_ends_with_its_sources(client, llm):
    assert ask(client, pregunta="k") == [
        ("token", {"texto": "Sobre "}), ("token", {"texto": "k"}), ("token", {"texto": " [S1]."}),
        ("fin", {"respuesta": "Sobre k [S1].", "fuentes": [SOURCE]})]


def test_mode_and_history_reach_the_model(client, llm):
    ask(client, pregunta="k", modo="programador",
        historial=[{"pregunta": "antes", "respuesta": "lo dicho"}])

    messages = llm.asked[0]
    assert "Mode: PROGRAMMER" in messages[0]["content"]
    assert [m["content"] for m in messages[1:3]] == ["antes", "lo dicho"]


def test_an_answer_without_sources_is_warned(client, llm):
    llm.behaviour = lambda question: ["No sé."]

    found = ask(client, pregunta="k")

    assert [name for name, _ in found] == ["token", "aviso", "fin"]
    assert "no cita ninguna fuente" in found[1][1]["texto"]


def test_project_sources_and_notices(client, llm, project):  # noqa: F811
    found = ask(client, pregunta="berenjena", proyecto=str(project), archivo="fusion.py")

    assert found[-1][1]["fuentes"][0] == {
        "ref": "S1", "archivo": "fusion.py", "linea_inicial": 1, "linea_final": 2,
        "origen": "proyecto"}


def test_fragments_do_not_use_the_generator(client, monkeypatch, project):  # noqa: F811
    monkeypatch.setattr(engine, "load_generator", lambda: pytest.fail("no hace falta el modelo"))

    response = client.post("/api/fragmentos",
                           json={"pregunta": "fusionar", "proyecto": str(project)})

    assert response.status_code == 200
    assert response.json()["avisos"] == []
    assert response.json()["fragmentos"][:2] == [
        {"archivo": "fusion.py", "linea_inicial": 1, "linea_final": 2, "origen": "proyecto",
         "texto": "def fusionar(k=60):\n    return k"},
        {"archivo": "docs/fusión.md", "linea_inicial": 3, "linea_final": 7, "origen": "manual",
         "texto": "La fusión usa k igual a 60."}]


@pytest.mark.parametrize("route", ["/api/preguntar", "/api/fragmentos"])
@pytest.mark.parametrize("body, message", [
    ({"pregunta": "  "}, "vacía"),
    ({}, "pregunta"),
    ({"pregunta": "k", "modo": "poeta"}, "modo"),
    ({"pregunta": "k", "proyect": "x"}, "proyect"),
    ({"pregunta": "k", "historial": [{"pregunta": "a"}]}, "historial"),
    ({"pregunta": "k", "archivo": "fusion.py"}, "indica también `proyecto`"),
    ({"pregunta": "k", "proyecto": ""}, "ruta completa"),
    ({"pregunta": "k", "proyecto": "relativa"}, "ruta completa"),
    ({"pregunta": "k", "proyecto": "{p}/no-existe"}, "No es una carpeta"),
    ({"pregunta": "k", "proyecto": "{p}", "archivo": "no-existe.py"}, "No se puede leer"),
    ({"pregunta": "k", "proyecto": "{p}", "archivo": "../fuera.py"}, "fuera de la carpeta"),
    ({"pregunta": "k", "proyecto": "{p}", "archivo": ".env"}, "secretos"),
    ({"pregunta": "k", "proyecto": "{p}", "archivo": ""}, "archivo"),
])
def test_bad_input_is_explained_before_anything_else(
        client, llm, project, route, body, message):  # noqa: F811
    (project / ".env").write_text("CLAVE=1", encoding="utf-8")
    (project.parent / "fuera.py").write_text("x = 1", encoding="utf-8")
    if "proyecto" in body:
        body = {**body, "proyecto": body["proyecto"].replace("{p}", project.as_posix())}

    response = client.post(route, json=body)

    assert response.status_code == 400, response.text
    assert message in response.json()["error"]
    assert not llm.asked


def test_a_body_that_is_not_json_is_explained(client):
    response = client.post("/api/preguntar", content="{",
                           headers={"Content-Type": "application/json"})

    assert response.status_code == 400 and "JSON" in response.json()["error"]


@pytest.mark.parametrize("headers, status", [
    ({"Host": "atacante.example:8000"}, 403),
    ({"Host": "127.0.0.1.atacante.example"}, 403),
    ({"Origin": "http://atacante.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Origin": "http://127.0.0.1:9999"}, 403),
    ({"Origin": LOCAL}, 200),
    ({"Host": "localhost:8000", "Origin": "http://localhost:8000"}, 200),
])
def test_only_this_computer_and_this_origin(client, llm, headers, status):
    assert client.post("/api/preguntar", json={"pregunta": "k"},
                       headers=headers).status_code == status
    assert client.get("/api/estado", headers=headers).status_code == status
    assert bool(llm.asked) == (status == 200)


@pytest.mark.parametrize("content_type", [
    "text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""])
def test_a_post_a_page_could_send_without_preflight_is_refused(client, llm, content_type):
    response = client.post("/api/preguntar", content=json.dumps({"pregunta": "k"}),
                           headers={"Content-Type": content_type})

    assert response.status_code == 415
    assert not llm.asked


def test_there_is_no_cors_permission(client):
    response = client.options("/api/preguntar", headers={
        "Origin": "http://atacante.example", "Access-Control-Request-Method": "POST"})

    assert "access-control-allow-origin" not in response.headers


def fail_with(exception):
    def pieces(question):
        yield "Vale"
        raise exception
    return pieces


@pytest.mark.parametrize("exception, message", [
    (RuntimeError("Respuesta incompleta."), "Respuesta incompleta."),
    (KeyError("interno"), "Error inesperado"),
    (type("OutOfMemoryError", (RuntimeError,), {})("interno: CUDA out of memory"), "sin memoria"),
])
def test_a_failure_in_the_middle_is_an_error_event(client, llm, exception, message):
    llm.behaviour = fail_with(exception)

    found = ask(client, pregunta="k")

    assert [name for name, _ in found] == ["token", "error"]
    assert message in found[-1][1]["mensaje"]
    assert "Traceback" not in found[-1][1]["mensaje"] and "interno" not in found[-1][1]["mensaje"]
    llm.behaviour = None
    assert ask(client, pregunta="otra")[-1][0] == "fin"  # no queda nada bloqueado


def test_an_unexpected_failure_shows_no_internals(index, monkeypatch):  # noqa: F811
    def fail():
        raise KeyError("interno")

    monkeypatch.setattr(api.service, "state", fail)
    with TestClient(api.create_app(index), base_url=LOCAL, raise_server_exceptions=False) as client:
        response = client.get("/api/estado")

    assert response.status_code == 500
    assert response.json() == {"error": api.UNEXPECTED}


def test_without_manuals_only_the_project_can_be_asked(tmp_path, llm, project):  # noqa: F811
    with TestClient(api.create_app(tmp_path / "nada"), base_url=LOCAL) as client:
        found = ask(client, pregunta="k")
        assert [name for name, _ in found] == ["error"]
        assert "No hay índice" in found[0][1]["mensaje"]
        response = client.post("/api/fragmentos", json={"pregunta": "k"})
        assert response.status_code == 503 and "No hay índice" in response.json()["error"]

        found = ask(client, pregunta="fusionar", proyecto=str(project))
        assert found[0][0] == "aviso" and "sin manuales" in found[0][1]["texto"]
        assert found[-1][0] == "fin"
    assert not (tmp_path / "nada").exists()


def test_the_index_is_opened_once_and_closed_with_the_server(index, llm, monkeypatch):  # noqa: F811
    opened, closed = [], []
    init, close = VectorStore.__init__, VectorStore.close
    monkeypatch.setattr(VectorStore, "__init__",
                        lambda self, *a, **k: (opened.append(1), init(self, *a, **k))[1])
    monkeypatch.setattr(VectorStore, "close", lambda self: (closed.append(1), close(self))[1])

    with TestClient(api.create_app(index), base_url=LOCAL) as client:
        ask(client, pregunta="k")
        ask(client, pregunta="k")
        assert (len(opened), len(closed)) == (1, 0)

    assert (len(opened), len(closed)) == (1, 1)


def test_simultaneous_searches_take_turns_on_the_index(client, monkeypatch):
    searching, overlaps = [], []
    search = VectorStore.search

    def spy(store, *args, **kwargs):
        searching.append(1)
        overlaps.append(len(searching))
        time.sleep(0.2)
        try:
            return search(store, *args, **kwargs)
        finally:
            searching.pop()

    monkeypatch.setattr(VectorStore, "search", spy)
    threads = [Thread(target=client.post, args=("/api/fragmentos",),
                      kwargs={"json": {"pregunta": "k"}}) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert overlaps == [1, 1, 1, 1]


def test_two_questions_at_once_do_not_mix_and_state_keeps_answering(client, llm, monkeypatch):
    monkeypatch.setattr(ollama, "list_models", lambda **options: [])
    started, release = Event(), Event()

    def slow(question):
        yield f"{question}-1 "
        started.set()
        release.wait(10)
        yield f"{question}-2"

    llm.behaviour = slow
    answers = {}

    def run(question):
        answers[question] = ask(client, pregunta=question)

    first, second = Thread(target=run, args=("uno",)), Thread(target=run, args=("dos",))
    first.start()
    assert started.wait(5)
    second.start()
    start = time.monotonic()
    assert client.get("/api/estado").status_code == 200
    assert client.post("/api/fragmentos", json={"pregunta": "k"}).status_code == 200
    assert time.monotonic() - start < 5
    release.set()
    first.join(10)
    second.join(10)

    for question in ("uno", "dos"):
        assert answers[question][-1][1]["respuesta"] == f"{question}-1 {question}-2"
    assert any("otra pregunta" in data.get("texto", "") for name, data in answers["dos"]
               if name == "aviso")


class Caller:
    """Una petición ASGI de la que se puede colgar a voluntad."""

    def __init__(self, app, question, **body):
        self.hang_up = asyncio.Event()
        self.body = b""
        self._received = [{"type": "http.request",
                           "body": json.dumps({"pregunta": question, **body}).encode()}]
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                 "http_version": "1.1", "method": "POST", "path": "/api/preguntar",
                 "raw_path": b"/api/preguntar", "query_string": b"", "root_path": "",
                 "scheme": "http", "server": ("127.0.0.1", 8000), "client": ("127.0.0.1", 5),
                 "headers": [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")]}
        self.task = asyncio.create_task(app(scope, self.receive, self.send))

    async def receive(self):
        if self._received:
            return self._received.pop()
        await self.hang_up.wait()
        return {"type": "http.disconnect"}

    async def send(self, message):
        self.body += message.get("body", b"")


async def until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "no ha ocurrido"
        await asyncio.sleep(0.01)


def test_hanging_up_before_the_first_token_stops_the_engine_and_frees_the_turn(
        index, monkeypatch):  # noqa: F811
    server = SilentOllama()
    monkeypatch.setattr(engine, "load_generator", lambda: (
        OllamaLLM("m:1b", url=server.url), WordCounter(), GenerationConfig()))
    app = api.create_app(index)

    async def scenario():
        first = Caller(app, "uno")
        await until(server.asked.is_set)

        first.hang_up.set()

        await until(server.hung_up.is_set)
        await asyncio.wait_for(first.task, 5)
        fake = FakeLLM()
        monkeypatch.setattr(engine, "load_generator",
                            lambda: (fake, WordCounter(), GenerationConfig()))
        monkeypatch.setattr(api.service, "model_settings", lambda: {"generador": "otro"})
        second = Caller(app, "dos")
        await asyncio.wait_for(second.task, 5)
        assert b"event: fin" in second.body

    try:
        asyncio.run(scenario())
    finally:
        server.close()


def test_a_question_abandoned_while_waiting_never_reaches_the_model(index, llm):  # noqa: F811
    release = Event()

    def slow(question):
        release.wait(10)
        yield "Vale [S1]."

    llm.behaviour = slow
    app = api.create_app(index)

    async def scenario():
        first = Caller(app, "uno")
        await until(lambda: llm.asked)
        second = Caller(app, "dos")
        await until(lambda: b"event: aviso" in second.body)
        second.hang_up.set()
        await asyncio.wait_for(second.task, 5)
        release.set()
        await asyncio.wait_for(first.task, 5)
        third = Caller(app, "tres")
        await asyncio.wait_for(third.task, 5)

    asyncio.run(scenario())

    assert [m[-1]["content"].split("<question>\n")[1].split("\n")[0] for m in llm.asked] == [
        "uno", "tres"]


def use_settings(monkeypatch, **settings):
    monkeypatch.setattr(api.service, "generator_engine", lambda: settings.get("motor", "ollama"))
    monkeypatch.setattr(api.service, "generator_model", lambda: "modelo:1b")


@pytest.mark.parametrize("installed, available, detail", [
    ([{"name": "modelo:1b", "size": 1}], True, None),
    ([{"name": "otro:1b", "size": 1}], False, "ollama pull modelo:1b"),
])
def test_state_says_the_model_and_whether_it_is_ready(
        client, monkeypatch, installed, available, detail):
    use_settings(monkeypatch)
    monkeypatch.setattr(model_choice.ollama, "list_models", lambda **options: installed)

    state = client.get("/api/estado").json()

    assert (state["motor"], state["modelo"], state["disponible"]) == ("ollama", "modelo:1b", available)
    assert state["detalle"] is None if detail is None else detail in state["detalle"]


def test_state_is_quick_when_ollama_does_not_answer(client, monkeypatch):
    use_settings(monkeypatch)
    with socket.create_server(("127.0.0.1", 0)) as mute:  # acepta y no contesta
        url = f"http://127.0.0.1:{mute.getsockname()[1]}"
        monkeypatch.setattr(model_choice.ollama, "list_models", partial(ollama.list_models, url))
        start = time.monotonic()

        state = client.get("/api/estado").json()

    assert time.monotonic() - start < 4
    assert state["disponible"] is False and "Ollama" in state["detalle"]


def test_state_explains_a_broken_configuration(client, monkeypatch):
    def fail():
        raise ValueError("Motor desconocido: 'vllm'.")

    monkeypatch.setattr(api.service, "generator_engine", fail)

    state = client.get("/api/estado").json()

    assert state["disponible"] is False and "vllm" in state["detalle"]


def test_it_only_listens_on_this_computer(monkeypatch):
    calls = []
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **options: calls.append(options))

    api.main(["--puerto", "8765"])

    assert calls[0]["host"] == "127.0.0.1" and calls[0]["port"] == 8765


@pytest.fixture
def linked(tmp_path):
    """Un proyecto con un import de cada clase, en los dos sentidos."""
    files = {
        "a.py": "import requests\nfrom pkg.b import f, nada\nfrom pkg.falta import x\n"
                "from pkg import secrets\nimport json\n",
        "json.py": "def propio(): pass\n",
        "pkg/__init__.py": "",
        "pkg/b.py": "from pkg.c import g\ndef f(): g()\n",
        "pkg/c.py": "def g(): pass\n",
        "pkg/secrets.py": "CLAVE = 1\n",
        "usa.py": "from a import f\n",
        "roto.py": "def (:\n",
        "notas.md": "nada\n",
    }
    folder = tmp_path / "enlazado"
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder


def test_dependencies_are_given_as_data_without_model_or_index(client, monkeypatch, linked):
    monkeypatch.setattr(engine, "load_generator", lambda: pytest.fail("no hace falta el modelo"))
    monkeypatch.setattr(api.service, "open_index", lambda *a: pytest.fail("ni el índice"))

    response = client.post("/api/dependencias",
                           json={"proyecto": str(linked), "archivo": "a.py"})

    assert response.status_code == 200, response.text
    found = response.json()
    assert found.pop("avisos") == [
        "roto.py no se puede analizar (errores de sintaxis o código demasiado anidado): "
        "de él solo se siguen los import de una línea."]
    assert found == {
        "archivo": "a.py",
        "depende_de": [{"archivo": "json.py", "distancia": 1},
                       {"archivo": "pkg/b.py", "distancia": 1},
                       {"archivo": "pkg/c.py", "distancia": 2}],
        "dependen_de_el": [{"archivo": "usa.py", "distancia": 1}],
        "externas": ["requests"],
        "sin_resolver": ["nada (no está definido en pkg/b.py)", "pkg.falta"],
        "dudosas": [],
        "no_se_leen": ["pkg/secrets.py"],
    }


def test_typescript_projects_are_followed_too(client, tmp_path):
    root = tmp_path / "web"
    root.mkdir()
    (root / "app.tsx").write_text('import { sumar } from "./suma";\nsumar(1);\n', encoding="utf-8")
    (root / "suma.ts").write_text("export function sumar(a: number) { return a; }\n", encoding="utf-8")

    found = client.post("/api/dependencias", json={
        "proyecto": str(root), "archivo": "suma.ts"}).json()
    fragments = client.post("/api/fragmentos", json={
        "pregunta": "sumar", "proyecto": str(root), "archivo": "app.tsx"}).json()["fragmentos"]

    assert found["dependen_de_el"] == [{"archivo": "app.tsx", "distancia": 1}]
    assert {"app.tsx", "suma.ts"} <= {f["archivo"] for f in fragments}


def test_depth_limits_how_far_dependencies_are_followed(client, linked):
    found = client.post("/api/dependencias", json={
        "proyecto": str(linked), "archivo": "pkg/c.py", "profundidad": 1}).json()

    assert found["dependen_de_el"] == [{"archivo": "pkg/b.py", "distancia": 1}]


@pytest.mark.parametrize("body, message", [
    ({"archivo": "a.py"}, "proyecto"),
    ({"proyecto": "{p}"}, "archivo"),
    ({"proyecto": "relativa", "archivo": "a.py"}, "ruta completa"),
    ({"proyecto": "{p}/no-existe", "archivo": "a.py"}, "No es una carpeta"),
    ({"proyecto": "{p}", "archivo": "a.py", "profundidad": 0}, "1 o más"),
    ({"proyecto": "{p}", "archivo": "a.py", "profundidad": -3}, "1 o más"),
    ({"proyecto": "{p}", "archivo": "no.py"}, "No se puede leer"),
    ({"proyecto": "{p}", "archivo": "../fuera.py"}, "fuera de la carpeta"),
    ({"proyecto": "{p}", "archivo": "pkg/secrets.py"}, "secretos"),
    ({"proyecto": "{p}", "archivo": "notas.md"}, "archivos .py"),
    ({"proyecto": "{p}", "archivo": "pkg"}, "no es un archivo"),
])
def test_dependencies_of_what_cannot_be_followed_are_explained(client, linked, body, message):
    (linked.parent / "fuera.py").write_text("x = 1", encoding="utf-8")
    if "proyecto" in body:
        body = {**body, "proyecto": body["proyecto"].replace("{p}", linked.as_posix())}

    response = client.post("/api/dependencias", json=body)

    assert response.status_code == 400, response.text
    assert message in response.json()["error"]


def notices(found):
    return [data["texto"] for name, data in found if name == "aviso"]


def test_an_answer_cut_at_the_length_limit_is_warned_before_the_end(client, llm):
    def cut(question):
        llm.truncated = True
        yield "Vale [S1]"

    llm.behaviour = cut

    found = ask(client, pregunta="k")

    assert [name for name, _ in found] == ["token", "aviso", "fin"]
    assert "incompleta" in found[1][1]["texto"] and "`respuesta`" in found[1][1]["texto"]


def test_project_notices_reach_questions_and_fragments(client, llm, project):  # noqa: F811
    body = {"pregunta": "berenjena", "proyecto": str(project)}

    found = ask(client, **body)
    fragments = client.post("/api/fragmentos", json=body).json()

    assert [name for name, _ in found][:2] == ["aviso", "token"]
    assert "nada relacionado" in notices(found)[0]
    assert "nada relacionado" in fragments["avisos"][0]


def test_a_file_that_does_not_fit_is_warned(client, monkeypatch, project):  # noqa: F811
    tiny = GenerationConfig(max_rag_tokens=3)  # ni la cabecera del fragmento cabe
    monkeypatch.setattr(engine, "load_generator", lambda: (FakeLLM(), WordCounter(), tiny))

    found = ask(client, pregunta="fusionar", proyecto=str(project), archivo="fusion.py")

    assert any("fusion.py no ha cabido" in text for text in notices(found))


def test_hanging_up_stops_reading_the_project(index, llm, project, monkeypatch):  # noqa: F811
    for number in range(100):
        (project / f"m{number:03}.py").write_text("x = 1", encoding="utf-8")
    read, real = [], project_reading._read_text

    def slow(root, path):
        read.append(path)
        time.sleep(0.05)
        return real(root, path)

    monkeypatch.setattr(project_reading, "_read_text", slow)
    app = api.create_app(index)

    async def scenario():
        caller = Caller(app, "k", proyecto=str(project))
        await until(lambda: len(read) > 3)
        caller.hang_up.set()
        await asyncio.wait_for(caller.task, 5)
        await asyncio.sleep(0.5)
        stopped_at = len(read)
        following = Caller(app, "otra")
        await asyncio.wait_for(following.task, 5)
        assert b"event: fin" in following.body and b"otra pregunta" not in following.body
        assert len(read) == stopped_at < 50

    asyncio.run(scenario())
    assert len(llm.asked) == 1


def test_questions_are_answered_in_the_order_they_arrive(index, llm):  # noqa: F811
    release = Event()

    def held(question):
        release.wait(10)
        yield "Vale [S1]."

    llm.behaviour = held
    app = api.create_app(index)
    names = ["q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7"]

    async def scenario():
        callers = [Caller(app, names[0])]
        await until(lambda: llm.asked)
        for name in names[1:]:
            callers.append(Caller(app, name))
            await until(lambda: b"event: aviso" in callers[-1].body)
        await asyncio.sleep(0.35)  # las que esperan han tenido que volver a probar
        release.set()
        await asyncio.wait_for(asyncio.gather(*(c.task for c in callers)), 10)

    asyncio.run(scenario())

    assert [m[-1]["content"].split("<question>\n")[1].split("\n")[0] for m in llm.asked] == names


def test_closing_the_server_ends_a_half_answer_with_an_error_event(index, llm):  # noqa: F811
    release = Event()

    def held(question):
        yield "Vale"
        release.wait(10)

    llm.behaviour = held
    app = api.create_app(index)

    async def scenario():
        caller = Caller(app, "k")
        await until(lambda: b"event: token" in caller.body)
        caller.task.cancel()  # lo que hace uvicorn al agotar el plazo de cierre
        await asyncio.wait_for(caller.task, 5)
        assert events(caller.body.decode())[-1][0] == "error"
        assert "cerrado" in events(caller.body.decode())[-1][1]["mensaje"]

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_the_server_does_not_wait_for_the_answer_to_end_when_closing(monkeypatch):
    calls = []
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **options: calls.append(options))

    api.main([])

    assert 0 < calls[0]["timeout_graceful_shutdown"] <= 5


@pytest.mark.parametrize("gpu, available, detail", [
    (None, False, "gráfica"), ("nvidia-smi", True, "se descargará"),
])
def test_state_with_transformers(client, monkeypatch, gpu, available, detail):
    use_settings(monkeypatch, motor="transformers")
    monkeypatch.setattr(api.service.shutil, "which", lambda name: gpu)
    monkeypatch.setattr(api.service, "installed_models", lambda engine, **options: [])

    state = client.get("/api/estado").json()

    assert state["disponible"] is available and detail in state["detalle"]


@pytest.mark.parametrize("site, status", [
    ("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200),
])
def test_requests_from_other_pages_without_origin_are_refused(client, llm, site, status):
    assert client.get("/api/estado", headers={"Sec-Fetch-Site": site}).status_code == status


@pytest.mark.parametrize("method, path, body, status, message", [
    ("get", "/api/nada", None, 404, "No existe"),
    ("get", "/api/preguntar", None, 405, "método"),
    ("post", "/api/preguntar", "[" * 100_000 + "]" * 100_000, 400, "No se puede"),
    ("post", "/api/preguntar", '{"pregunta": "' + "a" * 100_001 + '"}', 400, "demasiado largo"),
    ("post", "/api/preguntar", '{"pregunta": "' + "a" * 3_000_000 + '"}', 413, "demasiado grande"),
], ids=["ruta", "método", "anidado", "pregunta larga", "cuerpo enorme"])
def test_every_refusal_is_explained_the_same_way(
        client, llm, method, path, body, status, message):
    response = client.request(method, path, content=body,
                              headers={"Content-Type": "application/json"} if body else {})

    assert response.status_code == status, response.text[:300]
    assert list(response.json()) == ["error"] and message in response.json()["error"]


@pytest.mark.parametrize("route", ["/api/preguntar", "/api/fragmentos"])
def test_internal_errors_are_written_to_the_console(client, llm, monkeypatch, caplog, route):
    def fail(*args, **kwargs):
        raise ValueError("fallo nuestro")

    monkeypatch.setattr(VectorStore, "search", fail)

    client.post(route, json={"pregunta": "k"})

    assert "fallo nuestro" in caplog.text and "test_api.py" in caplog.text


def test_a_body_without_a_declared_size_is_refused(client, llm):
    response = client.post("/api/preguntar", content=iter([b'{"pregunta": "k"}']),
                           headers={"Content-Type": "application/json"})

    assert response.status_code == 411 and "tamaño" in response.json()["error"]
    assert not llm.asked
