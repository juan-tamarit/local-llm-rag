import tomllib
from types import SimpleNamespace

import pytest

from src import model_paths
from src.generation import llm, token_counter


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(model_paths, "ROOT", tmp_path)
    monkeypatch.setattr(model_paths, "MODELS_DIR", tmp_path / "models")
    return tmp_path


@pytest.fixture
def hub(monkeypatch):
    """Hugging Face simulado: anota las descargas y puede fallar a mitad."""
    state = SimpleNamespace(downloads=[], online=True, interrupted=False,
                            files=["config.json", "model.safetensors"])

    def repo_info(self, name):
        if not state.online:
            raise ConnectionError("sin conexión")
        siblings = [SimpleNamespace(rfilename=file) for file in state.files]
        return SimpleNamespace(sha="abc", siblings=siblings)

    def snapshot_download(name, revision, local_dir, ignore_patterns):
        if not state.online:
            return  # como el real: sin conexión no falla si la carpeta existe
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


def test_sustituye_una_carpeta_antigua_incompleta_aunque_haya_otra_parcial(repo, hub):
    antigua = repo / "models" / "org--modelo"
    parcial = repo / "models" / "org--modelo.parcial"
    antigua.mkdir(parents=True)
    (parcial / ".cache").mkdir(parents=True)
    (antigua / "resto").write_text("x", encoding="utf-8")

    model_paths.local_model_path("org/modelo")

    assert sorted(f.name for f in antigua.iterdir()) == ["config.json", "model.safetensors"]
    assert not parcial.exists()


def test_la_configuracion_local_manda_sobre_la_comun(repo):
    (repo / "config.toml").write_text('[modelos]\ngenerador = "org/comun"', encoding="utf-8")
    assert model_paths.generator_model() == "org/comun"
    (repo / "config.local.toml").write_text("[modelos]\ncontexto = 2048", encoding="utf-8")
    assert model_paths.generator_model() == "org/comun"
    (repo / "config.local.toml").write_text('[modelos]\ngenerador = "org/mio"', encoding="utf-8")
    assert model_paths.generator_model() == "org/mio"


@pytest.mark.parametrize("contenido, codificacion", [
    ("", "utf-8"),
    ("[modelos", "utf-8"),
    ('generador = "org/mio"', "utf-8"),
    ('[modelos]\ngenerador = "org/mio"', "utf-16"),
])
def test_configuracion_sin_modelo_o_mal_escrita_se_explica(repo, contenido, codificacion):
    (repo / "config.toml").write_text(contenido, encoding=codificacion)
    with pytest.raises(ValueError, match="config.toml"):
        model_paths.generator_model()


@pytest.mark.parametrize("contenido, aviso", [
    ('generador = "x"', "debe ir debajo"),
    ('[modelo]\ngenerador = "x"', "no se reconoce `modelo`"),
    ('modelos = "x"', "no se reconoce `modelos`"),
    ('[modelos]\ngeneradr = "x"', "ajuste `generadr`"),
    ('[modelos.otros]\nx = 1', "ajuste `otros`"),
    ('[modelos]\ngenerador = ""', "`generador` debe ser un texto"),
    ('[modelos]\nmotor = 1', "`motor` debe ser un texto"),
    ('[modelos]\ncontexto = "4096"', "`contexto` debe ser un número"),
    ('[modelos]\nrespuesta = 0', "`respuesta` debe ser un número"),
    ('[modelos]\ncontexto = true', "`contexto` debe ser un número"),
])
def test_lo_mal_escrito_en_la_configuracion_local_se_avisa(repo, contenido, aviso):
    (repo / "config.toml").write_text('[modelos]\ngenerador = "org/comun"', encoding="utf-8")
    (repo / "config.local.toml").write_text(contenido, encoding="utf-8")
    with pytest.raises(ValueError, match=f"config.local.toml.*{aviso}"):
        model_paths.generator_model()


@pytest.mark.parametrize("antes, despues", [
    ("", '[modelos]\ngenerador = "nuevo:1b"\n'),
    ('# mío\n[modelos]\n# elegido\ngenerador = "viejo:1b"  # rápido\ncontexto = 2048\n',
     '# mío\n[modelos]\n# elegido\ngenerador = "nuevo:1b"  # rápido\ncontexto = 2048\n'),
    ("[modelos]\ngenerador = 'viejo#1'", '[modelos]\ngenerador = "nuevo:1b"\n'),
    ("\ufeff[modelos]\r\ncontexto = 2048\r\n",
     '\ufeff[modelos]\r\ngenerador = "nuevo:1b"\r\ncontexto = 2048\r\n'),
    ("# solo un comentario", '# solo un comentario\n\n[modelos]\ngenerador = "nuevo:1b"\n'),
    ("[modelos]", '[modelos]\ngenerador = "nuevo:1b"\n'),
])
def test_guardar_un_ajuste_conserva_el_resto_del_archivo(repo, antes, despues):
    local = repo / "config.local.toml"
    if antes:
        local.write_bytes(antes.encode())
    model_paths.save_local_settings({"generador": "nuevo:1b"})
    assert local.read_bytes().decode() == despues
    assert [file.name for file in repo.iterdir()] == ["config.local.toml"]


def test_un_archivo_que_no_se_sabe_cambiar_se_deja_como_estaba(repo):
    local = repo / "config.local.toml"
    local.write_text('modelos = {generador = "viejo:1b"}\n', encoding="utf-8")
    before = local.read_bytes()
    with pytest.raises(ValueError, match="Edítalo a mano"):
        model_paths.save_local_settings({"generador": "nuevo:1b"})
    assert local.read_bytes() == before


def test_un_corte_al_guardar_no_deja_el_archivo_a_medias(repo, monkeypatch):
    local = repo / "config.local.toml"
    local.write_text('[modelos]\ngenerador = "viejo:1b"\n', encoding="utf-8")
    before = local.read_bytes()

    def cut(*args):
        raise OSError("corte")

    monkeypatch.setattr(model_paths.os, "replace", cut)
    with pytest.raises(RuntimeError, match="No se pudo guardar.*corte"):
        model_paths.save_local_settings({"generador": "nuevo:1b"})
    assert local.read_bytes() == before
    assert [file.name for file in repo.iterdir()] == ["config.local.toml"]


def test_un_cambio_que_perderia_ajustes_no_se_guarda(repo, monkeypatch):
    local = repo / "config.local.toml"
    local.write_text('[modelos]\ncontexto = 2048\n', encoding="utf-8")
    before = local.read_bytes()
    monkeypatch.setattr(model_paths, "_with_settings",
                        lambda text, changes: '[modelos]\ngenerador = "nuevo:1b"\n')
    with pytest.raises(ValueError, match="Edítalo a mano"):
        model_paths.save_local_settings({"generador": "nuevo:1b"})
    assert local.read_bytes() == before


@pytest.mark.parametrize("files", [
    ["README.md", "modelo-Q4.gguf"],
    ["config.json", "modelo-Q4.gguf"],
    ["model.safetensors"],
    ["config.json", "onnx/model.safetensors"],
])
def test_un_formato_no_compatible_se_rechaza_sin_descargar(repo, hub, files):
    hub.files = files
    with pytest.raises(RuntimeError, match="formato"):
        model_paths.local_model_path("org/modelo")
    assert hub.downloads == []


def test_un_nombre_de_ollama_con_transformers_pide_cambiar_los_dos(repo, hub):
    hub.online = False
    with pytest.raises(RuntimeError, match="cambiar los dos ajustes"):
        model_paths.local_model_path("qwen3.5:4b")


@pytest.mark.parametrize("module, name", [(llm, "LLM"), (token_counter, "TokenCounter")])
def test_generador_y_contador_usan_el_modelo_elegido(monkeypatch, module, name):
    class Requested(Exception):
        pass

    def fake_path(model_name):
        raise Requested(model_name)

    monkeypatch.setattr(llm.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module, "generator_model", lambda: "org/elegido")
    monkeypatch.setattr(module, "local_model_path", fake_path)
    with pytest.raises(Requested, match="org/elegido"):
        getattr(module, name)()


def test_el_repo_trae_ollama_con_un_modelo_por_defecto():
    common = tomllib.loads((model_paths.ROOT / "config.toml").read_text(encoding="utf-8"))
    assert common["modelos"] == {"motor": "ollama", "generador": "qwen3.5:4b"}
