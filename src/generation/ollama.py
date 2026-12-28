"""Generación con un modelo servido por Ollama. No importa torch ni transformers."""
from __future__ import annotations
import json
import re
import urllib.request
from http.client import HTTPException
from typing import Iterator
from urllib.error import HTTPError, URLError

from .base import GenerationConfig

OLLAMA_URL = "http://127.0.0.1:11434"
# Segundos sin recibir nada; en un ordenador sin gráfica la primera palabra tarda.
TIMEOUT = 600
# Sin proxy: el del sistema no sabe llegar a un servidor de este mismo ordenador.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class OllamaLLM:
    """Misma interfaz que LLM: generate() y generate_stream() a partir de mensajes de chat."""

    def __init__(self, model_name: str,
                 num_ctx: int = GenerationConfig.max_context_tokens, url: str = OLLAMA_URL):
        self.model_name = model_name
        self.num_ctx = num_ctx
        self.url = url

    def generate(self, messages: list[dict], max_new_tokens: int = 512,
                 temperature: float = 0.0) -> str:
        return "".join(self.generate_stream(messages, max_new_tokens, temperature)).strip()

    def generate_stream(self, messages: list[dict], max_new_tokens: int = 512,
                        temperature: float = 0.0) -> Iterator[str]:
        body = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {"num_ctx": self.num_ctx, "num_predict": max_new_tokens,
                        "temperature": temperature},
        }
        request = urllib.request.Request(
            f"{self.url}/api/chat", json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with _opener.open(request, timeout=TIMEOUT) as response:
                for line in response:
                    data = json.loads(line)
                    if "error" in data:
                        raise RuntimeError(f"Ollama interrumpió la respuesta: {data['error']}")
                    piece = data.get("message", {}).get("content")
                    if piece:
                        yield piece
                    if data.get("done"):
                        return
        except HTTPError as exc:
            raise RuntimeError(self._rejection(exc)) from exc
        except URLError as exc:
            raise RuntimeError(
                f"Ollama no responde en {self.url}. Abre Ollama (se instala desde "
                f"https://ollama.com) y vuelve a intentarlo. Detalle: {exc.reason}"
            ) from exc
        except (OSError, HTTPException, ValueError) as exc:
            raise RuntimeError(f"Respuesta incompleta: se cortó la conexión con Ollama: {exc}") from exc
        raise RuntimeError("Respuesta incompleta: Ollama la cortó antes de terminar.")

    def _rejection(self, exc: HTTPError) -> str:
        detail = exc.read().decode(errors="replace")
        if exc.code == 404 and "not found" in detail:
            return (f"El modelo '{self.model_name}' no está descargado en Ollama. "
                    f"Descárgalo con: ollama pull {self.model_name}")
        return f"Ollama rechazó la petición ({exc.code}): {detail}"


# Trozos que se cuentan como un token como mínimo: parejas de minúsculas, cada mayúscula
# (ambas con su espacio delante, que Qwen une a la palabra), tramos de espacios y cada
# dígito o símbolo suelto.
_PIECES = re.compile(r" ?(?:[a-z]{1,2}|[A-Z])|\s+|.", re.DOTALL)
# Marcas de rol que la plantilla de chat añade a cada mensaje y al arranque de la respuesta.
TEMPLATE_TOKENS = 10


class EstimatedTokenCounter:
    """Ollama no permite contar tokens antes de generar: se estiman por exceso."""

    # ponytail: heurística (del orden del doble de lo real en texto corriente, así que
    # cabe menos contexto); un contador exacto exigiría el tokenizador de cada modelo.
    def count(self, text: str) -> int:
        # Fuera de ASCII se cuentan bytes: ningún token ocupa menos de uno.
        return sum(1 if p.isascii() else len(p.encode()) for p in _PIECES.findall(text))

    def count_messages(self, messages: list[dict]) -> int:
        return TEMPLATE_TOKENS + sum(
            self.count(m["content"]) + TEMPLATE_TOKENS for m in messages)
