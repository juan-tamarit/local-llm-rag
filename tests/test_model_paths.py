from types import SimpleNamespace

import pytest

from src import model_paths


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(model_paths, "ROOT", tmp_path)
    monkeypatch.setattr(model_paths, "MODELS_DIR", tmp_path / "models")
    return tmp_path


@pytest.fixture
def hub(monkeypatch):
    """Hugging Face simulado: anota las descargas y puede fallar a mitad."""
    state = SimpleNamespace(downloads=[], online=True, interrupted=False)

    def repo_info(self, name):
        if not state.online:
            raise ConnectionError("sin conexión")
        return SimpleNamespace(sha="abc")

    def snapshot_download(name, revision, local_dir, ignore_patterns):
        state.downloads.append(name)
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "config.json").write_text("{}", encoding="utf-8")
        if state.interrupted:
            raise ConnectionError("conexión cortada")
        (local_dir / "model.safetensors").write_text("pesos", encoding="utf-8")

    monkeypatch.setattr(model_paths.HfApi, "repo_info", repo_info)
    monkeypatch.setattr(model_paths, "snapshot_download", snapshot_download)
    return state


def test_los_modelos_van_dentro_del_repo_desde_cualquier_carpeta(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert model_paths.MODELS_DIR.parent == model_paths.ROOT
    assert (model_paths.ROOT / "pyproject.toml").is_file()


def test_descarga_el_modelo_solo_la_primera_vez(repo, hub):
    path = model_paths.local_model_path("org/modelo")
    assert path == str(repo / "models" / "org--modelo")
    assert (repo / "models" / "org--modelo" / "model.safetensors").is_file()

    hub.online = False
    assert model_paths.local_model_path("org/modelo") == path
    assert hub.downloads == ["org/modelo"]


def test_una_descarga_cortada_no_se_da_por_buena_y_se_puede_repetir(repo, hub):
    hub.interrupted = True
    with pytest.raises(RuntimeError, match="org/modelo"):
        model_paths.local_model_path("org/modelo")
    hub.online = False
    with pytest.raises(RuntimeError, match="conexión"):
        model_paths.local_model_path("org/modelo")

    hub.online, hub.interrupted = True, False
    assert (repo / "models" / "org--modelo").is_dir() is False
    model_paths.local_model_path("org/modelo")
    assert (repo / "models" / "org--modelo" / "model.safetensors").is_file()


def test_retoma_una_carpeta_anterior_sin_configuracion(repo, hub):
    (repo / "models" / "org--modelo").mkdir(parents=True)
    model_paths.local_model_path("org/modelo")
    assert (repo / "models" / "org--modelo" / "config.json").is_file()


def test_la_configuracion_local_manda_sobre_la_comun(repo):
    (repo / "config.toml").write_text('[modelos]\ngenerador = "org/comun"', encoding="utf-8")
    assert model_paths.generator_model() == "org/comun"
    (repo / "config.local.toml").write_text("[otra]\nx = 1", encoding="utf-8")
    assert model_paths.generator_model() == "org/comun"
    (repo / "config.local.toml").write_text('[modelos]\ngenerador = "org/mio"', encoding="utf-8")
    assert model_paths.generator_model() == "org/mio"


@pytest.mark.parametrize("contenido", ["", "[modelos"])
def test_configuracion_sin_modelo_o_mal_escrita_se_explica(repo, contenido):
    (repo / "config.toml").write_text(contenido, encoding="utf-8")
    with pytest.raises(ValueError, match="config.toml"):
        model_paths.generator_model()


def test_el_repo_trae_un_modelo_por_defecto():
    assert "/" in model_paths.generator_model()
