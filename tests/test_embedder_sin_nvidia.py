import pytest
import torch

from src.embeddings.embedder import _disable_cuda_capture_query


@pytest.mark.parametrize("hay_nvidia", [False, True])
def test_solo_se_sustituye_la_consulta_sin_nvidia(monkeypatch, hay_nvidia):
    def original():
        return "consulta real"

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", original)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: hay_nvidia)

    _disable_cuda_capture_query()

    assert torch.cuda.is_current_stream_capturing() == ("consulta real" if hay_nvidia else False)
