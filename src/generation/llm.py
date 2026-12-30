# src/generation/llm.py
from __future__ import annotations
import logging
from threading import Event, Thread
from typing import Iterator

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from src.model_paths import generator_model, local_model_path
from .base import Cancellation

logger = logging.getLogger(__name__)


class LLM:
    """Modelo generativo residente en GPU (NF4 + cómputo FP16, sin offloading)."""

    def __init__(self, model_name: str | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA no disponible: el generador debe ejecutarse en GPU.")
        model_name = model_name or generator_model()
        self.model_name = model_name
        path = local_model_path(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            quantization_config=quant,
            device_map={"": 0},          # todo en la GPU 0, sin CPU offloading
            dtype=torch.float16,
            local_files_only=True,
        )
        self.model.eval()
        self.truncated = False  # la última respuesta llegó al límite de tokens
        logger.info("Modelo %s cargado (VRAM asignada: %.2f GB)",
                    model_name, torch.cuda.memory_allocated() / 1024**3)

    def _inputs(self, messages: list[dict]):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)

    def _gen_kwargs(self, max_new_tokens: int, temperature: float) -> dict:
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            kwargs.update(do_sample=False)
        return kwargs

    def generate(self, messages: list[dict], max_new_tokens: int = 512,
                 temperature: float = 0.0) -> str:
        inputs = self._inputs(messages)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **self._gen_kwargs(max_new_tokens, temperature))
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        self.truncated = len(new_tokens) >= max_new_tokens
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate_stream(self, messages: list[dict], max_new_tokens: int = 512,
                        temperature: float = 0.0,
                        cancel: Cancellation | None = None) -> Iterator[str]:
        """Si se cancela con `cancel` o se cierra el generador, el modelo deja de generar."""
        cancel = cancel or Cancellation()
        if cancel.cancelled:
            return
        inputs = self._inputs(messages)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        abandoned = Event()
        self.truncated = False

        def stop(input_ids, scores):  # se consulta tras cada token
            return torch.full((input_ids.shape[0],), abandoned.is_set() or cancel.cancelled,
                              dtype=torch.bool, device=input_ids.device)

        kwargs = dict(**inputs, streamer=streamer,
                      stopping_criteria=StoppingCriteriaList([stop]),
                      **self._gen_kwargs(max_new_tokens, temperature))
        failures: list[Exception] = []

        def _run():
            try:
                with torch.inference_mode():
                    out = self.model.generate(**kwargs)
                self.truncated = out.shape[1] - inputs["input_ids"].shape[1] >= max_new_tokens
            except Exception as exc:
                failures.append(exc)
                streamer.end()  # si no, quien lee esperaría para siempre

        thread = Thread(target=_run, daemon=True)
        thread.start()
        try:
            for piece in streamer:
                yield piece
        finally:
            abandoned.set()
            thread.join()
        if failures:
            logger.error("El modelo ha fallado al generar", exc_info=failures[0])
            raise RuntimeError(
                "El modelo ha fallado a mitad de la respuesta; puede que la gráfica se haya "
                "quedado sin memoria. El detalle está en la consola.") from failures[0]
