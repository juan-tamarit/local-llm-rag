# src/generation/token_counter.py
from __future__ import annotations
from transformers import AutoTokenizer
from src.model_paths import generator_model, local_model_path


class TokenCounter:
    def __init__(self, model_name: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(
            local_model_path(model_name or generator_model()), local_files_only=True
        )

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_messages(self, messages: list[dict]) -> int:
        """Tokens del prompt completo, incluidos los tokens especiales de la
        plantilla y el arranque de la respuesta del asistente."""
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return len(self.tokenizer.encode(rendered, add_special_tokens=False))