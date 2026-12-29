"""Motor Ollama contra un servidor simulado: no necesita Ollama, gráfica ni modelos."""
import json
import runpy
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from src import model_paths
from src.generation import engine, llm as transformers_llm, token_counter
from src.generation.ollama import EstimatedTokenCounter, OllamaLLM, pull_model
from src.generation.pipeline import RAGGenerator
from src.retrieval.base import RetrievalResult

MESSAGES = [{"role": "user", "content": "hola"}]


def piece(text, done=False, **extra):
    return {"message": {"role": "assistant", "content": text, **extra}, "done": done}


@pytest.fixture
def server():
    """Responde a cualquier POST con las líneas JSON y el estado que ponga la prueba."""
    state = SimpleNamespace(status=200, lines=[piece("Hola", done=True)], requests=[])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append((self.path, json.loads(body)))
            self.send_response(state.status)
            self.end_headers()
            for line in state.lines:
                self.wfile.write(json.dumps(line).encode() + b"\n")

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()
    httpd.server_close()


def test_responde_de_una_vez_y_en_streaming_sin_el_razonamiento(server):
    server.lines = [piece("", thinking="a ver..."), piece(" Hola"), piece(" mundo "),
                    piece("", done=True)]
    llm = OllamaLLM("modelo:1b", url=server.url)
    assert list(llm.generate_stream(MESSAGES)) == [" Hola", " mundo "]
    assert llm.generate(MESSAGES) == "Hola mundo"


def test_anota_si_la_respuesta_llego_al_limite(server):
    llm = OllamaLLM("modelo:1b", url=server.url)
    for reason, truncated in (("length", True), ("stop", False)):
        server.lines = [{**piece("Ho", done=True), "done_reason": reason}]
        llm.generate(MESSAGES)
        assert llm.truncated is truncated


def test_envia_el_modelo_y_los_limites(server):
    OllamaLLM("modelo:1b", num_ctx=2048, url=server.url).generate(
        MESSAGES, max_new_tokens=64, temperature=0.2)
    path, body = server.requests[0]
    assert path == "/api/chat"
    assert body == {"model": "modelo:1b", "messages": MESSAGES, "stream": True, "think": False,
                    "truncate": False,
                    "options": {"num_ctx": 2048, "num_predict": 64, "temperature": 0.2}}


@pytest.mark.parametrize("lines, message", [
    ([piece("Ho"), {"error": "sin memoria"}], "sin memoria"),
    ([piece("Ho")], "incompleta"),
    ([], "incompleta"),
])
def test_una_respuesta_interrumpida_es_un_error(server, lines, message):
    server.lines = lines
    llm = OllamaLLM("modelo:1b", url=server.url)
    with pytest.raises(RuntimeError, match=message):
        llm.generate(MESSAGES)
    with pytest.raises(RuntimeError, match=message):
        list(llm.generate_stream(MESSAGES))


@pytest.mark.parametrize("status, error, message", [
    (404, "model 'modelo:1b' not found", "ollama pull modelo:1b"),
    (500, "no cabe en memoria", "no cabe en memoria"),
    (400, "request (900 tokens) exceeds the available context size (256 tokens)", "no caben"),
])
def test_un_rechazo_de_ollama_se_explica(server, status, error, message):
    server.status, server.lines = status, [{"error": error}]
    with pytest.raises(RuntimeError, match=message):
        OllamaLLM("modelo:1b", url=server.url).generate(MESSAGES)


def test_un_prompt_que_no_cabe_no_culpa_solo_a_la_pregunta(server):
    server.status, server.lines = 400, [{"error": "exceeds the available context size"}]
    with pytest.raises(RuntimeError, match="documentos y el historial"):
        OllamaLLM("modelo:1b", url=server.url).generate(MESSAGES)


def test_un_nombre_de_hugging_face_con_ollama_pide_cambiar_los_dos(server):
    server.status, server.lines = 404, [{"error": "model 'org/modelo' not found"}]
    with pytest.raises(RuntimeError, match="cambiar los dos ajustes"):
        OllamaLLM("org/modelo", url=server.url).generate(MESSAGES)
    server.status, server.lines = 200, [{"error": "file does not exist"}]
    with pytest.raises(RuntimeError, match="cambiar los dos ajustes"):
        pull_model("org/modelo", lambda *progress: None, url=server.url)


def test_la_descarga_en_ollama_informa_del_progreso(server):
    server.lines = [{"status": "pulling manifest"},
                    {"status": "pulling abc", "completed": 5, "total": 10},
                    {"status": "success"}]
    progress = []
    pull_model("modelo:1b", lambda *step: progress.append(step), url=server.url)
    assert server.requests == [("/api/pull", {"model": "modelo:1b", "stream": True})]
    assert progress == [("pulling manifest", None, None), ("pulling abc", 5, 10)]


@pytest.mark.parametrize("lines, message", [
    ([{"status": "pulling abc"}, {"error": "disco lleno"}], "disco lleno"),
    ([{"status": "pulling abc"}], "se cortó"),
])
def test_una_descarga_en_ollama_que_no_termina_es_un_error(server, lines, message):
    server.lines = lines
    with pytest.raises(RuntimeError, match=message):
        pull_model("modelo:1b", lambda *progress: None, url=server.url)


def test_con_ollama_cerrado_dice_que_hay_que_abrirlo():
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as closed:
        port = closed.server_port
    with pytest.raises(RuntimeError, match="Abre Ollama"):
        OllamaLLM("modelo:1b", url=f"http://127.0.0.1:{port}").generate(MESSAGES)


@pytest.mark.parametrize("text, real", [       # real: contado con el tokenizador de Qwen2.5
    ("", 0),
    ("La configuración común se versiona.", 8),
    ("def cargar_modelo(nombre: str) -> None:\n    return BASE_URL", 15),
    ("31415926535", 11),
    ("x[i]+=(a!=b);", 8),
    ("ñá€", 3),
    ("数据库连接", 2),
    ("\r\n" * 500, 125),
    ("  \n\t \n" * 200, 400),
    (" " * 500, 5),
])
def test_la_estimacion_de_tokens_no_se_queda_corta(text, real):
    assert EstimatedTokenCounter().count(text) >= real


def test_la_estimacion_no_desperdicia_la_mitad_del_contexto():
    assert EstimatedTokenCounter().count("La configuración común se versiona.") < 2 * 8


def test_la_estimacion_del_prompt_cuenta_la_plantilla_de_chat():
    counter = EstimatedTokenCounter()
    assert counter.count_messages(MESSAGES) > counter.count("hola")


def test_da_las_mismas_fuentes_validadas_que_el_generador_actual(server):
    server.lines = [piece("Ver [S1] y [S7]."), piece("", done=True)]
    result = RetrievalResult(chunk_id="c0", score=1.0, payload={
        "source": "db.py", "start_line": 1, "end_line": 3, "content": "def connect(): ..."})
    retriever = SimpleNamespace(search_hybrid=lambda question, filters=None: [result])
    rag = RAGGenerator(retriever, OllamaLLM("modelo:1b", url=server.url), EstimatedTokenCounter())

    answer = rag.answer("¿Cómo se conecta?")
    streamed = list(rag.answer_stream("¿Cómo se conecta?"))

    assert answer.cited_refs == ["S1"] and answer.invalid_refs == ["S7"]
    assert answer.sources == [{"ref": "S1", "chunk_id": "c0", "source": "db.py",
                               "start_line": 1, "end_line": 3, "origin": "manual"}]
    assert streamed[-1] == ("done", answer)


def write_config(tmp_path, monkeypatch, text):
    monkeypatch.setattr(model_paths, "ROOT", tmp_path)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")


def test_cada_ajuste_se_resuelve_por_separado(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, '[modelos]\nmotor = "ollama"\ngenerador = "comun:1b"')
    (tmp_path / "config.local.toml").write_text('[modelos]\ngenerador = "mio:1b"', encoding="utf-8")
    llm, counter, config = engine.load_generator()
    assert isinstance(llm, OllamaLLM) and isinstance(counter, EstimatedTokenCounter)
    assert llm.model_name == "mio:1b"
    assert llm.num_ctx == config.max_context_tokens == 4096


def test_los_limites_de_la_configuracion_llegan_a_ollama_y_al_prompt(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, '[modelos]\nmotor = "ollama"\ngenerador = "x:1b"\n'
                                        'contexto = 2048\nrespuesta = 128')
    llm, _, config = engine.load_generator()
    assert llm.num_ctx == config.max_context_tokens == 2048
    assert config.max_new_tokens == 128


def test_una_respuesta_que_no_deja_sitio_al_prompt_se_avisa(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, '[modelos]\ncontexto = 512')
    with pytest.raises(ValueError, match="debe ser menor"):
        engine.generation_config()


def test_transformers_recibe_el_modelo_elegido(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch,
                 '[modelos]\nmotor = "transformers"\ngenerador = "org/modelo"')
    monkeypatch.setattr(transformers_llm, "LLM", lambda name: ("llm", name))
    monkeypatch.setattr(token_counter, "TokenCounter", lambda name: ("counter", name))
    llm, counter, _ = engine.load_generator()
    assert (llm, counter) == (("llm", "org/modelo"), ("counter", "org/modelo"))


def test_un_motor_desconocido_nombra_los_admitidos(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, '[modelos]\nmotor = "vllm"\ngenerador = "x"')
    with pytest.raises(ValueError, match='vllm.*"ollama".*"transformers"'):
        engine.load_generator()


@pytest.mark.parametrize("motor, expected", [
    ("ollama", ["intfloat/multilingual-e5-small"]),
    ("transformers", ["org/modelo", "intfloat/multilingual-e5-small"]),
])
def test_la_descarga_por_adelantado_solo_baja_lo_que_usa_el_motor(
        tmp_path, monkeypatch, motor, expected):
    write_config(tmp_path, monkeypatch, f'[modelos]\nmotor = "{motor}"\ngenerador = "org/modelo"')
    downloads = []
    monkeypatch.setattr(model_paths, "local_model_path", downloads.append)
    runpy.run_module("scripts.download_models")
    assert downloads == expected


def test_usar_ollama_no_carga_torch_ni_transformers(tmp_path):
    (tmp_path / "config.toml").write_text(
        '[modelos]\nmotor = "ollama"\ngenerador = "modelo:1b"', encoding="utf-8")
    code = ("import sys, pathlib\n"
            "from src import model_paths\n"
            "from src.generation import engine, pipeline\n"
            "model_paths.ROOT = pathlib.Path(sys.argv[1])\n"
            "engine.load_generator()\n"
            "print(sorted({'torch', 'transformers'} & set(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=model_paths.ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
