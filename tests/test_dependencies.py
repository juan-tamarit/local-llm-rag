"""De qué depende cada archivo, qué se cuenta de ello al modelo y la orden `dependencias`."""
import pytest

from src import dependencies_cli
from src.dependencies import DependencyGraph
from src.generation.context_builder import build_context
from src.project import ProjectRetriever

PRICES = '''"""Precios."""
IVA = 0.21


@cache
def calcular(precio: float,
             iva: float = IVA) -> float:
    """El precio con impuestos.

    Detalle largo.
    """
    return precio * (1 + iva)  # cuerpo
'''


def tree(files):
    return DependencyGraph(files)


def used(files, path="main.py", lines=None):
    return {d.name: d for d in tree(files).used_definitions(path, lines)}


@pytest.mark.parametrize("statement, call", [
    ("import tienda.precios", "tienda.precios.calcular(1)"),
    ("import tienda.precios as p", "p.calcular(1)"),
    ("from tienda import precios", "precios.calcular(1)"),
    ("from tienda.precios import calcular as c", "c(1)"),
    ("from tienda.precios import *", "calcular(1)"),
    ("def f():\n    from tienda.precios import calcular", "calcular(1)"),
    ("if TYPE_CHECKING:\n    from tienda.precios import calcular", "calcular(1)"),
    ("try:\n    from tienda.precios import calcular\nexcept ImportError:\n    pass", "calcular(1)"),
], ids=["punteado", "alias de módulo", "submódulo", "alias", "estrella", "en función",
        "TYPE_CHECKING", "try"])
@pytest.mark.parametrize("folder", ["", "src/"], ids=["raíz", "src"])
@pytest.mark.parametrize("init", [True, False], ids=["paquete", "sin __init__"])
def test_every_way_of_importing_reaches_the_definition(statement, call, folder, init):
    files = {f"{folder}tienda/precios.py": PRICES, "tests/main.py": f"{statement}\n{call}\n"}
    if init:
        files[f"{folder}tienda/__init__.py"] = ""

    definition = used(files, "tests/main.py")["calcular"]

    assert definition.path == f"{folder}tienda/precios.py"
    assert tree(files).imports("tests/main.py").files[0].startswith(f"{folder}tienda/")


def test_signature_has_decorators_and_description_but_not_the_body():
    definition = used({"precios.py": PRICES, "main.py": "from precios import calcular\ncalcular"}
                      )["calcular"]

    assert definition.signature == ('@cache\ndef calcular(precio: float, iva: float=IVA) -> float:\n'
                                    '    """El precio con impuestos."""')
    assert "# cuerpo" in definition.body and definition.body.startswith("@cache")
    assert (definition.start_line, definition.end_line) == (5, 12)


def test_relative_imports_and_reexports_in_init():
    files = {
        "app/__init__.py": "",
        "app/comun.py": "def registrar(texto): pass\n",
        "app/tienda/__init__.py": "from .precios import calcular\nfrom .precios import *\n",
        "app/tienda/precios.py": PRICES,
        "app/tienda/caja.py": "from . import precios\nfrom ..comun import registrar as r\n"
                              "precios.calcular(r)\n",
        "main.py": "from app.tienda import calcular, IVA\ncalcular(IVA)\n",
    }

    assert set(used(files, "app/tienda/caja.py")) == {"calcular", "registrar"}
    found = used(files)
    assert found["calcular"].path == found["IVA"].path == "app/tienda/precios.py"
    assert tree(files).dependencies("main.py") == [
        ("app/tienda/__init__.py", 1), ("app/tienda/precios.py", 2)]


def test_methods_used_through_an_imported_class_even_if_inherited():
    files = {
        "base.py": "class Base:\n    def guardar(self):\n        pass\n",
        "cesta.py": "from base import Base\n\nclass Cesta(Base):\n    def __init__(self, n): pass\n"
                    "    def total(self) -> int:\n        \'\'\'Suma.\'\'\'\n        return 1\n    def vaciar(self): pass\n",
        "main.py": "from cesta import Cesta\nc = Cesta(1)\nc.total()\nc.guardar()\n",
    }

    found = used(files)

    assert "def __init__(self, n):" in found["Cesta"].signature
    assert 'def total(self) -> int:\n        """Suma."""' in found["Cesta"].signature
    assert "# other methods: vaciar" in found["Cesta"].signature
    assert "def guardar(self):" in found["Base"].signature


def test_only_what_the_given_lines_use():
    files = {"m.py": "def a(): pass\ndef b(): pass\n",
             "main.py": "from m import a, b\n\ndef uno():\n    a()\n\ndef dos():\n    b()\n"}

    assert list(used(files, lines=[(6, 7)])) == ["b"]


def test_external_unresolved_and_stdlib_names():
    found = tree({
        "tienda/__init__.py": "",
        "tienda/logging.py": "",
        "tienda/main.py": "import logging, sys\nimport numpy.linalg\nimport tienda.nada\n"
                          "from .otro import x\nfrom tienda import inventada\n",
    }).imports("tienda/main.py")

    assert found.external == ["logging", "sys", "numpy"]  # no el logging.py del paquete
    assert found.unresolved == ["tienda.nada", ".otro",
                                "inventada (no está definido en tienda/__init__.py)"]
    assert found.files == ["tienda/__init__.py"]


def test_script_next_to_a_module_with_a_stdlib_name_sees_it():
    assert tree({"logging.py": "", "main.py": "import logging\n"}
                ).imports("main.py").files == ["logging.py"]


def test_project_folder_that_is_the_package():
    graph = DependencyGraph({"__init__.py": "", "a.py": "", "b.py": "from tienda import a\n"},
                            root_name="tienda")

    assert graph.imports("b.py").files == ["a.py"]


def test_cycles_depth_and_dependents():
    project = tree({"a.py": "import b\n", "b.py": "import c\n", "c.py": "import a\n",
                    "d.py": "import a\n"})

    assert project.dependencies("a.py") == [("b.py", 1), ("c.py", 2)]
    assert project.dependencies("a.py", depth=1) == [("b.py", 1)]
    assert project.dependents("a.py") == [("c.py", 1), ("d.py", 1), ("b.py", 2)]


def test_reexport_cycle_does_not_loop():
    files = {"a.py": "from b import x\n", "b.py": "from a import x\n",
             "main.py": "from a import x\nx()\n"}

    assert used(files) == {}


def test_syntax_errors_empty_and_unread_files():
    files = {
        "roto.py": "from m import f\nimport os\ndef g(:\n    f()\n",
        "usa_roto.py": "from roto import g\nimport roto\nimport vacio\nimport secreto\ng()\n",
        "vacio.py": "",
        "secreto.py": None,
        "m.py": "def f(): pass\n",
    }

    assert list(used(files, "roto.py")) == ["f"]
    project = tree(files)
    assert used(files, "usa_roto.py") == {}
    found = project.imports("usa_roto.py")
    assert found.files == ["roto.py", "vacio.py"] and found.unread == ["secreto.py"]
    assert not found.unresolved
    assert project.dependencies("usa_roto.py") == [("roto.py", 1), ("vacio.py", 1), ("m.py", 2)]
    assert project.broken == {"roto.py"}


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def shop(tmp_path):
    return write(tmp_path, {
        "tienda/precios.py": PRICES,
        "tienda/pedidos.py": "import requests\nfrom tienda.precios import calcular\n"
                             "from secrets import CLAVE\n\n"
                             "def total_pedido(lineas):\n    return sum(map(calcular, lineas))\n",
        "secrets.py": "CLAVE = 'no-leer'\n",
    })


@pytest.mark.parametrize("file", ["tienda/pedidos.py", None], ids=["--archivo", "por la pregunta"])
def test_context_has_the_asked_code_first_and_then_the_signatures(shop, file):
    results = ProjectRetriever(shop, file).search_hybrid("¿Qué hace total_pedido?")

    assert results[0].payload["source"] == "tienda/pedidos.py"
    assert results[1].payload["content_type"] == "signature"
    assert results[1].payload["source"] == "tienda/precios.py"
    text = "\n".join(r.content for r in results)
    assert "External, not part of the project: requests\n" in text
    assert "Project files that are never read: secrets.py" in text
    assert "no-leer" not in text


def test_git_ignored_files_are_not_followed(shop):
    import subprocess

    write(shop, {".gitignore": "precios.py\n"})
    subprocess.run(["git", "-C", str(shop), "init"], check=True, capture_output=True)

    results = ProjectRetriever(shop, "tienda/pedidos.py").search_hybrid("total")

    assert all("cuerpo" not in r.content and r.payload.get("content_type") != "signature"
               for r in results)


def signatures_of(shop, budget):
    results = ProjectRetriever(shop, "tienda/pedidos.py").search_hybrid("total_pedido")
    return build_context(results, len, budget)


def test_body_enters_only_if_there_is_room_left(shop):
    write(shop, {"tienda/precios.py": PRICES.replace("    return", "    # " + "largo " * 100 + "\n    return")})
    roomy = signatures_of(shop, 5000)[1].text
    tight = signatures_of(shop, 1000)[1].text

    assert "# cuerpo" in roomy and "Type: code" in roomy
    assert "# cuerpo" not in tight and "def calcular" in tight


def test_signatures_take_at_most_their_share_and_no_fragment_slot(tmp_path):
    names = [f"f{i}" for i in range(20)]
    write(tmp_path, {
        "m.py": "".join(f"def {n}():\n    return 1\n" for n in names),
        "main.py": f"from m import {', '.join(names)}\n"
                   + "".join(f"def usa{i}():\n    return {', '.join(names)}\n" for i in range(6)),
    })
    results = ProjectRetriever(tmp_path, "main.py").search_hybrid("usa0")

    chunks = build_context(results, len, 3000, max_chunks=3)

    signatures = [c for c in chunks if c.source == "m.py"]
    assert signatures and sum(c.source == "main.py" for c in chunks) == 3


def test_command_shows_both_directions(shop, capsys, monkeypatch):
    monkeypatch.chdir(shop)

    dependencies_cli.main(["tienda/pedidos.py"])
    assert capsys.readouterr().out == (
        "tienda/pedidos.py\nDepende de:\n  tienda/precios.py\n"
        "Dependen de él: ningún archivo del proyecto\n"
        "Dependencias externas (no se leen): requests\n"
        "Del proyecto, pero no se leen: secrets.py\n")

    dependencies_cli.main(["tienda/precios.py", "--proyecto", str(shop)])
    assert "Dependen de él:\n  tienda/pedidos.py\n" in capsys.readouterr().out


@pytest.mark.parametrize("args, message", [
    (["secrets.py"], "secretos"), (["no.py"], "No se puede leer"),
])
def test_command_explains_what_it_cannot_read(shop, args, message):
    with pytest.raises(SystemExit) as error:
        dependencies_cli.main([*args, "--proyecto", str(shop)])

    assert message in str(error.value.code)
