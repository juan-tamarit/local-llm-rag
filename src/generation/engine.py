"""Carga el generador y su contador de tokens según el motor de la configuración."""
from __future__ import annotations

from src.model_paths import generator_engine, generator_model
from .base import GenerationConfig


def load_generator(config: GenerationConfig = GenerationConfig()):
    """Devuelve (llm, counter), listos para RAGGenerator."""
    engine, model_name = generator_engine(), generator_model()
    # Cada motor se importa solo si se usa: torch y transformers tardan en cargar.
    if engine == "ollama":
        from .ollama import EstimatedTokenCounter, OllamaLLM
        return OllamaLLM(model_name, config.max_context_tokens), EstimatedTokenCounter()
    from .llm import LLM
    from .token_counter import TokenCounter
    return LLM(model_name), TokenCounter(model_name)
