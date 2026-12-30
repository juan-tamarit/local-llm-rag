"""Dejar de generar cuando ya nadie espera la respuesta, con cada motor. Sin gráfica ni modelos."""
import json
import socket
import time
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import torch

from src.generation.base import Cancellation
from src.generation.llm import LLM
from src.generation.ollama import OllamaLLM

MESSAGES = [{"role": "user", "content": "hola"}]


class SilentOllama:
    """Recibe la pregunta, contesta `lines` (o nada) y anota cuándo le cuelgan."""

    def __init__(self, *lines):
        self.lines = lines
        self.asked, self.hung_up = Event(), Event()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        connection, _ = self.listener.accept()
        with connection:
            connection.recv(65536)
            if self.lines:
                connection.sendall(b"HTTP/1.0 200 OK\r\n\r\n" + b"".join(
                    json.dumps({"message": {"content": text}, "done": False}).encode() + b"\n"
                    for text in self.lines))
            self.asked.set()
            try:
                while connection.recv(65536):
                    pass
            except OSError:
                pass
            self.hung_up.set()

    def close(self):
        self.listener.close()


@pytest.mark.parametrize("lines", [(), ("Ho",)], ids=["sin primer token", "a mitad"])
def test_cancelar_cuelga_a_ollama_y_acaba_sin_error(lines):
    server, cancel, pieces, ended = SilentOllama(*lines), Cancellation(), [], Event()

    def read():
        pieces.extend(OllamaLLM("m:1b", url=server.url).generate_stream(MESSAGES, cancel=cancel))
        ended.set()

    Thread(target=read, daemon=True).start()
    try:
        assert server.asked.wait(5)
        time.sleep(0.2)  # ya está esperando datos

        cancel.cancel()

        assert ended.wait(5), "la lectura sigue bloqueada"
        assert server.hung_up.wait(5), "Ollama no se entera"
        assert pieces == list(lines)
    finally:
        server.close()


def test_lo_ya_cancelado_no_llega_a_pedirse():
    cancel = Cancellation()
    cancel.cancel()

    assert list(OllamaLLM("m:1b", url="http://127.0.0.1:9").generate_stream(
        MESSAGES, cancel=cancel)) == []


class Words:
    def decode(self, ids, **options):
        return "".join(f"w{i} " for i in ids)


def transformers_llm(generate):
    llm = LLM.__new__(LLM)  # sin cargar nada en la gráfica
    llm.tokenizer = SimpleNamespace(decode=Words().decode, eos_token_id=0)
    llm.model = SimpleNamespace(generate=generate)
    llm._inputs = lambda messages: {"input_ids": torch.tensor([[1]])}
    return llm


def endless(steps):
    """Un `generate` que solo acaba si se lo pide el criterio de parada."""
    def generate(input_ids, streamer, stopping_criteria, **options):
        streamer.put(input_ids)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            time.sleep(0.01)
            steps.append(1)
            streamer.put(torch.tensor([7]))
            if stopping_criteria(input_ids, None).all():
                break
        streamer.end()
    return generate


@pytest.mark.parametrize("how", ["cancelar", "abandonar"])
def test_transformers_deja_de_generar(how):
    steps, cancel = [], Cancellation()
    stream = transformers_llm(endless(steps)).generate_stream(MESSAGES, cancel=cancel)
    next(stream)
    start = time.monotonic()

    if how == "cancelar":
        cancel.cancel()
        list(stream)
    else:
        stream.close()

    assert time.monotonic() - start < 2


def test_un_fallo_del_modelo_de_transformers_no_deja_colgado_a_quien_espera():
    def generate(**options):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")

    with pytest.raises(RuntimeError, match="a mitad") as failure:
        list(transformers_llm(generate).generate_stream(MESSAGES))

    assert "CUDA" not in str(failure.value)
