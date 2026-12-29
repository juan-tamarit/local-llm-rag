# src/generation/pipeline.py
from __future__ import annotations
from typing import TYPE_CHECKING, Iterator

from src.retrieval.hybrid import HybridRetriever
from .base import Exchange, GenerationConfig, GenerationResult, Mode
from .citations import build_result
from .prompt_builder import build_prompt
from .prompts import build_system_prompt

if TYPE_CHECKING:  # importarlos de verdad cargaría torch aunque el motor sea Ollama
    from .llm import LLM
    from .ollama import EstimatedTokenCounter, OllamaLLM
    from .token_counter import TokenCounter


class RAGGenerator:
    """Consulta -> retrieval -> prompt -> LLM -> respuesta con referencias validadas."""

    def __init__(self, retriever: HybridRetriever, llm: LLM | OllamaLLM,
                 counter: TokenCounter | EstimatedTokenCounter,
                 config: GenerationConfig = GenerationConfig()):
        self.retriever = retriever
        self.llm = llm
        self.counter = counter
        self.config = config

    def prepare(self, question: str, mode: Mode = Mode.CONSULTANT,
                history: list[Exchange] | None = None, filters: dict | None = None):
        """El prompt que se enviaría al modelo, sin generar nada."""
        question = question.strip()
        if not question:
            raise ValueError("La pregunta está vacía.")
        results = self.retriever.search_hybrid(question, filters=filters)
        return build_prompt(
            system_prompt=build_system_prompt(mode), question=question,
            history=history or [], results=results,
            count_tokens=self.counter.count, count_messages=self.counter.count_messages,
            config=self.config,
        )

    def answer(self, question: str, mode: Mode = Mode.CONSULTANT,
               history: list[Exchange] | None = None,
               filters: dict | None = None) -> GenerationResult:
        parts = self.prepare(question, mode, history, filters)
        text = self.llm.generate(parts.messages, max_new_tokens=parts.max_new_tokens)
        return build_result(text, parts.context_chunks)

    def answer_stream(self, question: str, mode: Mode = Mode.CONSULTANT,
                      history: list[Exchange] | None = None,
                      filters: dict | None = None) -> Iterator[tuple[str, object]]:
        """Emite ("token", str) y, al final, ("done", GenerationResult). Pensado para SSE (Fase 7)."""
        parts = self.prepare(question, mode, history, filters)
        pieces: list[str] = []
        for piece in self.llm.generate_stream(parts.messages, max_new_tokens=parts.max_new_tokens):
            pieces.append(piece)
            yield "token", piece
        yield "done", build_result("".join(pieces).strip(), parts.context_chunks)