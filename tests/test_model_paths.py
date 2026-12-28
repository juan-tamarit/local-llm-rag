import pytest

from src import model_paths


def test_models_dir_no_depende_de_la_carpeta_actual(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert model_paths.MODELS_DIR.is_absolute()
    assert (model_paths.MODELS_DIR.parent / "pyproject.toml").is_file()


def test_devuelve_la_carpeta_del_modelo_descargado(tmp_path, monkeypatch):
    monkeypatch.setattr(model_paths, "MODELS_DIR", tmp_path)
    carpeta = tmp_path / "org--modelo"
    carpeta.mkdir()
    (carpeta / "config.json").write_text("{}", encoding="utf-8")
    assert model_paths.local_model_path("org/modelo") == str(carpeta)


@pytest.mark.parametrize("a_medias", [False, True])
def test_modelo_ausente_o_a_medias_explica_como_descargarlo(tmp_path, monkeypatch, a_medias):
    monkeypatch.setattr(model_paths, "MODELS_DIR", tmp_path)
    if a_medias:
        (tmp_path / "org--modelo").mkdir()
    with pytest.raises(FileNotFoundError, match=r"org/modelo.*scripts\.download_models"):
        model_paths.local_model_path("org/modelo")
