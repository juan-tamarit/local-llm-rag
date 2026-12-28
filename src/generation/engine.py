"""Carga el generador y su contador de tokens según el motor de la configuración."""
from __future__ import annotations

from src.model_paths import generator_engine, generator_model, model_settings
from .base import GenerationConfig


def generation_config() -> GenerationConfig:
    """Los presupuestos de GenerationConfig con los límites que ponga la configuración."""
    settings = model_settings()
    fields = {"contexto": "max_context_tokens", "respuesta": "max_new_tokens"}
    config = GenerationConfig(**{field: settings[key]
                                 for key, field in fields.items() if key in settings})
    if config.max_new_tokens >= config.max_context_tokens:
        raise ValueError(
            f"`respuesta` ({config.max_new_tokens}) debe ser menor que `contexto` "
            f"({config.max_context_tokens}): la respuesta sale de ese límite.")
    return config


def load_generator():
    """Devuelve (llm, counter, config), listos para RAGGenerator(retriever, *load_generator())."""
    engine, model_name, config = generator_engine(), generator_model(), generation_config()
    # Cada motor se importa solo si se usa: torch y transformers tardan en cargar.
    if engine == "ollama":
        from .ollama import EstimatedTokenCounter, OllamaLLM
        return OllamaLLM(model_name, config.max_context_tokens), EstimatedTokenCounter(), config
    from .llm import LLM
    from .token_counter import TokenCounter
    return LLM(model_name), TokenCounter(model_name), config
