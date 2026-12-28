import pytest
import torch

from src.embeddings import embedder


@pytest.mark.parametrize("hay_nvidia", [False, True])
def test_al_crear_el_embedder_solo_se_sustituye_la_consulta_sin_nvidia(monkeypatch, hay_nvidia):
    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass

        def get_embedding_dimension(self):
            return 384

    monkeypatch.setattr(embedder, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(embedder, "local_model_path", lambda name: name)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: "consulta real")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: hay_nvidia)

    embedder.Embedder()

    assert torch.cuda.is_current_stream_capturing() == ("consulta real" if hay_nvidia else False)
