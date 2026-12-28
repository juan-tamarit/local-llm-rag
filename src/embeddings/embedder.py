import logging
import warnings
from typing import List, Union

import torch
from sentence_transformers import SentenceTransformer
from src.model_paths import local_model_path

logger = logging.getLogger(__name__)

MAX_SEQ_LENGTH = 512  # límite real de multilingual-e5-small


def _disable_cuda_capture_query() -> None:
    """Evita que transformers cierre el proceso en equipos sin NVIDIA.

    Con PyTorch para CUDA en Windows y sin gráfica, esta consulta provoca una violación
    de acceso, que no se puede capturar. Sin CUDA la respuesta correcta es siempre False.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PyTorch avisa de que no hay gráfica: aquí es lo esperado
        has_cuda = torch.cuda.is_available()
    if not has_cuda:
        torch.cuda.is_current_stream_capturing = lambda: False


class Embedder:
    """Vectorización con intfloat/multilingual-e5-small (CPU por defecto)."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str = "cpu",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        _disable_cuda_capture_query()
        logger.info("Cargando '%s' en '%s'...", model_name, device)
        self.model = SentenceTransformer(
            local_model_path(model_name), device=device, local_files_only=True
        )
        self.model.max_seq_length = MAX_SEQ_LENGTH
        self.dimension: int = self.model.get_embedding_dimension()
        logger.info("Modelo cargado (dimensión %d).", self.dimension)

    def count_tokens(self, text: str, prefix: str = "passage: ") -> int:
        """Tokens que ocuparía el texto con su prefijo (para detectar truncamiento)."""
        return len(self.model.tokenizer.encode(prefix + text, add_special_tokens=True))

    def _encode(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

    def embed_passages(self, texts: Union[str, List[str]]) -> List[List[float]]:
        if isinstance(texts, str):
            texts = [texts]
        too_long = [t for t in texts if self.count_tokens(t) > MAX_SEQ_LENGTH]
        if too_long:
            logger.warning(
                "%d fragmento(s) superan %d tokens y se truncarán.",
                len(too_long), MAX_SEQ_LENGTH,
            )
        return self._encode([f"passage: {t}" for t in texts])

    def embed_queries(self, queries: Union[str, List[str]]) -> List[List[float]]:
        if isinstance(queries, str):
            queries = [queries]
        return self._encode([f"query: {q}" for q in queries])