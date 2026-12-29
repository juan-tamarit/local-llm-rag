"""Consulta y cambio del modelo, con Ollama y la descarga de Hugging Face simulados."""
import pytest

from scripts import model as command
from src import model_choice, model_paths
from src.model_choice import InstalledModel

COMMON = '[modelos]\nmotor = "ollama"\ngenerador = "comun:1b"\n'


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(model_paths, "ROOT", tmp_path)
    monkeypatch.setattr(model_paths, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "config.toml").write_text(COMMON, encoding="utf-8")
    return tmp_path


@pytest.fixture
def ollama(monkeypatch):
    """Ollama simulado: descargar añade el modelo a los instalados, salvo que falle."""
    installed = [
        {"name": "comun:1b", "size": 1_900_000_000, "capabilities": ["completion"]},
        {"name": "otro:latest", "size": 5, "capabilities": ["completion"]},
        {"name": "vectores:1b", "size": 5, "capabilities": ["embedding"]},
    ]
    pulls = []

    def pull_model(name, on_progress):
        pulls.append(name)
        if name == "no-existe":
            raise RuntimeError("no se pudo descargar")
        on_progress("pulling", 1, 2)
        installed.append({"name": f"{name}", "size": 7})

    monkeypatch.setattr(model_choice.ollama, "list_models", lambda: installed)
    monkeypatch.setattr(model_choice.ollama, "pull_model", pull_model)
    return pulls


def test_la_orden_ensena_el_modelo_en_uso_y_los_instalados(repo, ollama, capsys):
    command.main([])
    assert capsys.readouterr().out == (
        "Modelo en uso: comun:1b (motor ollama)\nInstalados para ollama:\n"
        " * comun:1b  1.9 GB\n   otro:latest  0.0 GB\n")


@pytest.mark.parametrize("name", ["otro", "OTRO:latest"])
def test_la_lista_marca_el_modelo_en_uso_aunque_se_escriba_de_otra_forma(
        repo, ollama, capsys, name):
    model_choice.set_model(name)
    command.main([])
    assert " * otro:latest" in capsys.readouterr().out
    assert ollama == []


@pytest.mark.parametrize("name, engine, message", [
    ("  ", None, "Indica el nombre"),
    ("otro", "desconocido", "Motor desconocido"),
    (model_paths.EMBEDDING_MODEL, "transformers", "no genera texto"),
])
def test_una_eleccion_que_no_vale_se_rechaza_sin_guardar(repo, ollama, name, engine, message):
    with pytest.raises(ValueError, match=message):
        model_choice.set_model(name, engine)
    assert not (repo / "config.local.toml").exists()


def test_un_modelo_instalado_se_elige_sin_descargar(repo, ollama):
    model_choice.set_model("otro")
    assert model_paths.generator_model() == "otro"
    assert ollama == []
    assert (repo / "config.toml").read_text(encoding="utf-8") == COMMON


def test_un_modelo_que_falta_se_descarga_y_ensena_el_progreso(repo, ollama, capsys):
    command.main(["nuevo:1b"])
    assert ollama == ["nuevo:1b"]
    assert capsys.readouterr().out == (
        "\rpulling  50% de 0.0 GB\nModelo en uso: nuevo:1b (motor ollama)\n")


@pytest.mark.parametrize("name, message", [
    ("no-existe", "no se pudo descargar"),
    ("vectores:1b", "no genera texto"),
])
def test_si_el_cambio_falla_se_mantiene_el_modelo_anterior(repo, ollama, name, message):
    model_choice.set_model("otro")
    before = (repo / "config.local.toml").read_bytes()
    with pytest.raises(SystemExit, match=message):
        command.main([name])
    assert (repo / "config.local.toml").read_bytes() == before


@pytest.mark.parametrize("local, message", [
    ("[modelo]", "no se reconoce"),
    ('modelos = {generador = "viejo:1b"}', "Edítalo a mano"),
])
def test_una_configuracion_que_no_se_puede_cambiar_se_avisa_antes_de_descargar(
        repo, ollama, local, message):
    (repo / "config.local.toml").write_text(local, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        model_choice.set_model("nuevo:1b", "ollama")
    assert ollama == []


def test_cambiar_de_motor_guarda_los_dos_ajustes(repo, monkeypatch):
    def download(name, on_progress):
        folder = model_paths.MODELS_DIR / name.replace("/", "--")
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(model_paths, "local_model_path", download)
    download(model_paths.EMBEDDING_MODEL, None)
    download("org/a-medias.parcial", None)
    model_choice.set_model("org/modelo", "transformers")
    assert model_paths.generator_engine() == "transformers"
    assert model_paths.generator_model() == "org/modelo"
    assert model_choice.installed_models("transformers") == [InstalledModel("org/modelo", 2)]


def test_si_la_descarga_de_hugging_face_falla_no_cambia_nada(repo, monkeypatch):
    def fail(name, on_progress):
        raise RuntimeError("sin conexión")

    monkeypatch.setattr(model_paths, "local_model_path", fail)
    with pytest.raises(RuntimeError, match="sin conexión"):
        model_choice.set_model("org/modelo", "transformers")
    assert not (repo / "config.local.toml").exists()
