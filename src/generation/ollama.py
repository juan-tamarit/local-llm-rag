"""Generación con un modelo servido por Ollama. No importa torch ni transformers."""
from __future__ import annotations
import json
import math
import re
import socket
import urllib.request
from http.client import HTTPConnection, HTTPException
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from src.model_paths import MISMATCH_HINT, ProgressCallback
from .base import Cancellation, GenerationConfig

OLLAMA_URL = "http://127.0.0.1:11434"
# Segundos sin recibir nada; en un ordenador sin gráfica la primera palabra tarda.
TIMEOUT = 600
# Sin proxy: el del sistema no sabe llegar a un servidor de este mismo ordenador.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def list_models(url: str = OLLAMA_URL, timeout: float = TIMEOUT) -> list[dict]:
    """Los modelos descargados en Ollama, con su nombre, su tamaño y lo que saben hacer."""
    return next(_json_lines(url, "/api/tags", timeout=timeout), {}).get("models", [])


def pull_model(name: str, on_progress: ProgressCallback, url: str = OLLAMA_URL) -> None:
    """Descarga un modelo en Ollama; si no termina bien, lanza RuntimeError."""
    for data in _json_lines(url, "/api/pull", {"model": name, "stream": True}):
        if "error" in data:
            raise RuntimeError(f"Ollama no pudo descargar '{name}': {data['error']}."
                               f"{_mismatch_hint(name)}")
        if data.get("status") == "success":
            return
        on_progress(data.get("status", ""), data.get("completed"), data.get("total"))
    raise RuntimeError(f"La descarga de '{name}' se cortó antes de terminar.")


def _json_lines(url: str, path: str, body: dict | None = None,
                timeout: float = TIMEOUT) -> Iterator[dict]:
    request = urllib.request.Request(
        url + path, None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with _opener.open(request, timeout=timeout) as response:
            for line in response:
                yield json.loads(line)
    except HTTPError as exc:
        raise RuntimeError(f"Ollama rechazó la petición ({exc.code}): "
                           f"{exc.read().decode(errors='replace')}") from exc
    except URLError as exc:
        raise RuntimeError(_unreachable(url, exc)) from exc
    except (OSError, HTTPException, ValueError) as exc:
        raise RuntimeError(f"Se cortó la conexión con Ollama: {exc}") from exc


def _unreachable(url: str, exc: OSError) -> str:
    return (f"Ollama no responde en {url}. Abre Ollama (se instala desde "
            f"https://ollama.com) y vuelve a intentarlo. Detalle: {getattr(exc, 'reason', exc)}")


def _hang_up(connection: socket.socket) -> None:
    """Corta la conexión aunque otro hilo esté esperando datos de ella; Ollama deja de generar."""
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # ya estaba cerrada


def _mismatch_hint(model_name: str) -> str:
    # "organización/modelo" sin etiqueta tiene pinta de nombre de Hugging Face.
    return f" {MISMATCH_HINT}" if "/" in model_name and ":" not in model_name else ""


class OllamaLLM:
    """Misma interfaz que LLM: generate() y generate_stream() a partir de mensajes de chat."""

    def __init__(self, model_name: str,
                 num_ctx: int = GenerationConfig.max_context_tokens, url: str = OLLAMA_URL):
        self.model_name = model_name
        self.num_ctx = num_ctx
        self.url = url
        self.truncated = False  # la última respuesta llegó al límite de tokens

    def generate(self, messages: list[dict], max_new_tokens: int = 512,
                 temperature: float = 0.0) -> str:
        return "".join(self.generate_stream(messages, max_new_tokens, temperature)).strip()

    def generate_stream(self, messages: list[dict], max_new_tokens: int = 512,
                        temperature: float = 0.0,
                        cancel: Cancellation | None = None) -> Iterator[str]:
        """Si se cancela con `cancel`, deja de generar y acaba sin error."""
        cancel = cancel or Cancellation()
        self.truncated = False
        body = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "think": False,
            # Sin esto, Ollama recorta el prompt que no cabe y no lo dice.
            "truncate": False,
            "options": {"num_ctx": self.num_ctx, "num_predict": max_new_tokens,
                        "temperature": temperature},
        }
        if cancel.cancelled:
            return
        # http.client y no urllib: para colgar hace falta la conexión antes de que Ollama conteste.
        # Tampoco usa el proxy del sistema.
        address = urlsplit(self.url)
        connection = HTTPConnection(address.hostname, address.port, timeout=TIMEOUT)
        try:
            try:
                connection.connect()
            except OSError as exc:
                raise RuntimeError(_unreachable(self.url, exc)) from exc
            cancel.on_cancel(lambda sock=connection.sock: _hang_up(sock))
            connection.request("POST", "/api/chat", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(self._rejection(response.status, response.read()))
                for line in response:
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(f"Ollama interrumpió la respuesta: {data['error']}")
                    piece = data.get("message", {}).get("content")
                    if piece:
                        yield piece
                    if data.get("done"):
                        self.truncated = data.get("done_reason") == "length"
                        return
        except (OSError, HTTPException, ValueError) as exc:
            if cancel.cancelled:
                return
            raise RuntimeError(f"Respuesta incompleta: se cortó la conexión con Ollama: {exc}") from exc
        finally:
            connection.close()
        if not cancel.cancelled:
            raise RuntimeError("Respuesta incompleta: Ollama la cortó antes de terminar.")

    def _rejection(self, status: int, body: bytes) -> str:
        detail = body.decode(errors="replace")
        if status == 404 and "not found" in detail:
            return (f"El modelo '{self.model_name}' no está descargado en Ollama. "
                    f"Descárgalo con: ollama pull {self.model_name}"
                    f"{_mismatch_hint(self.model_name)}")
        if "context size" in detail:
            return (f"La pregunta, los documentos y el historial no caben en el límite de "
                    f"{self.num_ctx} tokens. Acorta la pregunta, empieza una conversación "
                    f"nueva o sube `contexto` en config.local.toml. Detalle: {detail}")
        return f"Ollama rechazó la petición ({status}): {detail}"


# Palabras (con el espacio que Qwen les une delante), tramos de espacios y símbolos sueltos.
_LETTERS = "a-zA-ZáéíóúüñÁÉÍÓÚÜÑ"
_PIECES = re.compile(rf" ?(?P<word>[{_LETTERS}]+)|\s+|.", re.DOTALL)
_SUBWORDS = re.compile(r"[A-ZÁÉÍÓÚÜÑ]?[a-záéíóúüñ]+|[A-ZÁÉÍÓÚÜÑ]+")
# Marcas de rol que la plantilla de chat añade a cada mensaje y al arranque de la respuesta.
TEMPLATE_TOKENS = 10


class EstimatedTokenCounter:
    """Ollama no permite contar tokens antes de generar: se estiman por exceso."""

    # ponytail: heurística medida con el tokenizador de Qwen2.5 sobre los documentos y el
    # código de este repo: entre 1,1 y 3,1 veces lo real. Con palabras al azar se queda corta;
    # ahí Ollama rechaza el prompt si no cabe. Lo exacto exigiría el tokenizador de cada modelo.
    def count(self, text: str) -> int:
        total = 0
        for piece in _PIECES.finditer(text):
            if word := piece["word"]:
                total += sum(self._subword(w) for w in _SUBWORDS.findall(word))
            elif not piece[0].isascii():
                # Fuera de ASCII se cuentan bytes: ningún token ocupa menos de uno.
                total += len(piece[0].encode())
            else:
                # Un tramo de espacios y saltos cuesta más cuanto más largo.
                total += math.ceil(len(piece[0]) / 3)
        return total

    @staticmethod
    def _subword(word: str) -> int:
        # Las siglas y las palabras larguísimas se parten en trozos más pequeños.
        letters_per_token = 2 if word.isupper() or len(word) > 14 else 4
        return math.ceil(len(word) / letters_per_token)

    def count_messages(self, messages: list[dict]) -> int:
        return TEMPLATE_TOKENS + sum(
            self.count(m["content"]) + TEMPLATE_TOKENS for m in messages)
