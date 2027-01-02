# src/generation/base.py
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from threading import Event, Lock
from typing import Callable


class Mode(str, Enum):
    PROGRAMMER = "programmer"
    CONSULTANT = "consultant"


class Abandoned(Exception):
    """Ya nadie espera la respuesta: se deja a medias."""


class Cancellation:
    """Aviso de que ya nadie espera la respuesta; se puede dar desde cualquier hilo."""

    def __init__(self):
        self._event = Event()
        self._lock = Lock()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise Abandoned

    def on_cancel(self, callback: Callable[[], None]) -> None:
        """Se llama al cancelar, o ahora mismo si ya se ha cancelado."""
        with self._lock:
            if not self.cancelled:
                self._callbacks.append(callback)
                return
        callback()

    def cancel(self) -> None:
        with self._lock:
            self._event.set()
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback()


@dataclass(frozen=True)
class GenerationConfig:
    max_context_tokens: int = 4096      # presupuesto global del modelo
    max_rag_tokens: int = 2500
    max_rag_chunks: int = 5
    max_history_tokens: int = 500
    max_new_tokens: int = 512           # reserva para la respuesta


@dataclass(frozen=True)
class ContextChunk:
    ref: str                  # "S1", "S2"... (temporal)
    chunk_id: str             # persistente
    text: str                 # bloque formateado [DOCUMENT S1] ... Content: ...
    tokens: int
    source: str
    start_line: int | None = None
    end_line: int | None = None
    origin: str = "manual"    # "manual" o "project"


@dataclass
class GenerationResult:
    answer: str
    cited_refs: list[str] = field(default_factory=list)
    invalid_refs: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    context_chunks: list[ContextChunk] = field(default_factory=list)
    uncited: bool = False     # había contexto, pero la respuesta no cita ningún fragmento válido

@dataclass(frozen=True)
class Exchange:
    user: str
    assistant: str


@dataclass
class PromptParts:
    messages: list[dict]                 # formato chat: system / user / assistant ...
    context_chunks: list[ContextChunk]
    history: list[Exchange]
    prompt_tokens: int
    max_new_tokens: int