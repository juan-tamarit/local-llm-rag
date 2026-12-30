"""De qué depende cada archivo, qué se cuenta de ello al modelo y la orden `dependencias`."""
import subprocess
import time

import pytest

from src import dependencies_cli
from src.dependencies import DependencyGraph
from src.generation.context_builder import build_context
from src.generation.prompt_builder import GenerationConfig, build_prompt
from src.project import ProjectRetriever, read_files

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
    ("def f():\n    from tienda.precios import calcular", "    calcular(1)"),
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

    assert definition.signature() == ('@cache\ndef calcular(precio: float, iva: float=IVA) -> float:\n'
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

    assert "def __init__(self, n):" in found["Cesta"].signature()
    assert 'def total(self) -> int:\n        """Suma."""' in found["Cesta"].signature()
    assert "# other members: vaciar" in found["Cesta"].signature()
    assert "def guardar(self):" in found["Base"].signature()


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
    assert results[-1].payload["content_type"] == "signature"
    assert results[-1].payload["source"] == "tienda/precios.py"
    text = "\n".join(r.content for r in results)
    assert "Not in the project (external or not found): requests\n" in text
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
    write(shop, {"tienda/precios.py": PRICES.replace("    return", "    # " + "largo " * 300 + "\n    return")})
    roomy = signatures_of(shop, 5000)[-1].text
    tight = signatures_of(shop, 1700)[-1].text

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
        "Fuera del proyecto o no encontradas (no se leen): requests\n"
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


# --- lo que no puede fallar: dar un dato falso es peor que callar ---

def signatures(files, path="main.py", lines=None):
    found = tree(files).used_definitions(path, lines)
    return [(d.path, d.signature()) for d in found]


@pytest.mark.parametrize("folder", ["", "src/"], ids=["raíz", "src"])
def test_folder_without_init_does_not_hide_a_real_package(folder):
    project = tree({f"{folder}tienda/__init__.py": "def calcular(): pass\n",
                    "tests/tienda/test_precios.py": "from tienda import calcular\ncalcular()\n"})

    found = project.imports("tests/tienda/test_precios.py")

    assert found.files == [f"{folder}tienda/__init__.py"] and not found.unresolved


@pytest.mark.parametrize("file, statement, name", [
    ("alembic/env.py", "from alembic import context", "alembic"),
    ("alembic/env.py", "import alembic", "alembic"),
    ("docker/build.py", "from docker.errors import NotFound", "docker"),
    ("docker/build.py", "import docker\ndocker.from_env()", "docker"),
    ("platform/x.py", "from platform import system", "platform"),
    ("app/utils/x.py", "import logging", "logging"),
], ids=["nombre de la carpeta", "import simple", "submódulo", "atributo", "estándar", "dentro de un paquete"])
def test_folder_without_init_does_not_hide_what_is_outside(file, statement, name):
    files = {file: f"{statement}\n"}
    if file.startswith("app"):
        files.update({"app/__init__.py": "", "app/utils/logging.py": ""})

    found = tree(files).imports(file)

    assert found.external == [name] and not found.unresolved and not found.files


@pytest.mark.parametrize("module", [
    "from tkinter import *", "for Tk in range(1): pass", "with open('x') as Tk: pass",
    "if (Tk := 1): pass", "match 1:\n    case Tk: pass", "match {}:\n    case {**Tk}: pass",
    "def f():\n    global Tk\n    Tk = 1",
], ids=["estrella externa", "for", "with", "walrus", "match", "match resto", "global"])
def test_names_that_cannot_be_known_are_not_said_to_be_missing(module):
    files = {"compat.py": f"{module}\n", "main.py": "from compat import Tk\nTk()\n"}

    assert not tree(files).imports("main.py").unresolved
    assert signatures(files) == []


ONE = {"a.py": "def f(a): pass\n", "b.py": "def f(b): pass\n"}


@pytest.mark.parametrize("files, shown", [
    ({"main.py": "from m import f\nf()", "m.py": "def f(viejo): pass\ndef f(nuevo): pass\n"},
     ["def f(nuevo):"]),
    ({"main.py": "from m import f\nf()", "m.py": "from typing import overload\n@overload\n"
      "def f(a: int): ...\n@overload\ndef f(a: str): ...\ndef f(a): pass\n"}, []),
    ({"main.py": "from m import f\nf()", "m.py": "from a import *\nfrom b import *\n", **ONE},
     ["def f(b):"]),
    ({"main.py": "from a import *\nfrom b import *\nf()", **ONE}, ["def f(b):"]),
    ({"main.py": "from m import f\nf()", "m.py": "try:\n    from a import f\nexcept ImportError:"
      "\n    from b import f\n", **ONE}, []),
    ({"main.py": "from a import f\ndef f(propia): pass\nf()", **ONE}, []),
    ({"main.py": "from a import *\ndef f(propia): pass\nf()", **ONE}, []),
    ({"main.py": "from a import f\ndef g(f):\n    f()", **ONE}, []),
    ({"main.py": "from a import f\ndef g():\n    f = otra\n    f()", **ONE}, []),
    ({"main.py": "from a import f\n[f() for f in []]\nlambda f: f()", **ONE}, []),
    ({"main.py": "from a import f\nclass C:\n    f = 1\n    g = f", **ONE}, []),
    ({"main.py": "def g():\n    from a import f\ndef h():\n    f()", **ONE}, []),
], ids=["redefinida", "overload", "dos estrellas dentro", "dos estrellas", "try",
        "propia", "propia con estrella", "parámetro", "local", "comprensión", "clase",
        "import de otra función"])
def test_never_the_signature_of_another_function(files, shown):
    assert [text.split("\n")[0] for _, text in signatures(files)] == shown


def test_import_inside_a_function_counts_only_there():
    files = {"main.py": "def uno():\n    from a import f\n    f()\n\n"
                        "def dos():\n    from b import f\n    f()\n", **ONE}

    assert [path for path, _ in signatures(files, lines=[(1, 3)])] == ["a.py"]
    assert [path for path, _ in signatures(files, lines=[(5, 7)])] == ["b.py"]


def test_annotations_in_quotes_count_as_used():
    files = {"a.py": "class A: pass\n", "main.py": "from typing import TYPE_CHECKING\n"
             "if TYPE_CHECKING:\n    from a import A\n\ndef f(x: 'A') -> None: pass\n"}

    assert [path for path, _ in signatures(files)] == ["a.py"]


def test_class_attributes_and_grandparent_methods_are_shown():
    files = {
        "base.py": "class Abuela:\n    def guardar(self): pass\nclass Madre(Abuela): pass\n",
        "m.py": "from enum import Enum\nfrom base import Madre\nclass Estado(Madre, Enum):\n"
                "    PAGADO = 'p'\n    LARGO = '" + "x" * 500 + "'\n",
        "main.py": "from m import Estado\nEstado.PAGADO.guardar()\n",
    }

    text = dict(signatures(files))

    assert "PAGADO = 'p'" in text["m.py"] and "LARGO = ..." in text["m.py"]
    assert "def guardar(self):" in text["base.py"]


def shop_of(tmp_path, lines=10, helpers=8):
    """`cerrar_pedido`, larga, que usa varias funciones y algo de fuera."""
    names = [f"ayuda_{i}" for i in range(helpers)]
    write(tmp_path, {
        "ayuda.py": "".join(f"def {n}(valor):\n    return valor\n\n" for n in names),
        "main.py": f"import requests\nfrom ayuda import {', '.join(names)}\n\n"
                   "def cerrar_pedido(total):\n"
                   + "".join(f"    total = {names[i % helpers]}(total)\n" for i in range(lines))
                   + "    return total\n",
    })
    return ProjectRetriever(tmp_path, "main.py").search_hybrid("cerrar_pedido")


def plain(results):
    return [r for r in results if r.payload.get("content_type") not in ("signature", "imports")]


@pytest.mark.parametrize("budget", [600, 1200, 2500, 5000])
def test_signatures_never_displace_nor_repeat_the_asked_code(tmp_path, budget):
    results = shop_of(tmp_path, lines=60)

    without = build_context(plain(results), len, budget)
    chunks = build_context(results, len, budget, room=budget + 600)

    assert [c.chunk_id for c in chunks][:len(without)] == [c.chunk_id for c in without]
    shown = [(c.source, line) for c in chunks if c.start_line
             for line in range(c.start_line, c.end_line + 1)]
    assert len(shown) == len(set(shown))


def test_external_names_enter_before_the_signatures_and_cut_if_long(tmp_path):
    results = shop_of(tmp_path)
    code = sum(c.tokens for c in build_context(plain(results), len, 3000))

    chunks = build_context(results, len, 3000, room=code + 300)

    assert "requests" in chunks[len(build_context(plain(results), len, 3000))].text

    write(tmp_path, {"main.py": "".join(f"import paquete_{i}\n" for i in range(200))})
    long = ProjectRetriever(tmp_path, "main.py").search_hybrid("paquete")
    [note] = [c for c in build_context(long, len, 1500, room=3000) if "importaciones" in c.source]
    assert note.tokens <= 500 and note.text.endswith(", …")
    assert all(f"{name}," in note.text + "," for name in
               note.text.split(": ", 2)[-1].removesuffix(", …").split(", "))


def test_a_method_already_shown_is_not_repeated_in_its_class(tmp_path):
    write(tmp_path, {
        "cesta.py": "class Cesta:\n    def total(self):\n        return 'mango'\n\n"
                    "    def vaciar(self):\n        pass\n",
        "main.py": "from cesta import Cesta\nCesta().total()\nCesta().vaciar()\n",
    })
    results = ProjectRetriever(tmp_path, "main.py").search_hybrid("mango")
    method = [r for r in results if r.payload.get("section") == "Cesta.total"]
    others = [r for r in results if r not in method and r.payload["source"] == "main.py"
              or r.payload.get("content_type") == "signature"]

    text = "".join(c.text for c in build_context([*others[:1], *method, *others[1:]], len, 5000))

    assert text.count("def total") == 1 and "def vaciar" in text


DEEP = "def f():\n    pass\n\nif x:\n    pass\n" + "elif x:\n    pass\n" * 1500
NESTED = "x = " + "-" * 100_000 + "1\n"


@pytest.mark.parametrize("hard", [DEEP, NESTED], ids=["elif", "operadores"])
def test_one_hard_file_does_not_stop_the_question_or_the_command(tmp_path, capsys, hard):
    write(tmp_path, {"m.py": hard, "main.py": "from m import f\nf()\n"})

    assert ProjectRetriever(tmp_path, "main.py").search_hybrid("f")
    dependencies_cli.main(["main.py", "--proyecto", str(tmp_path)])

    assert "m.py" in capsys.readouterr().out


def test_star_imports_stay_fast():
    constants = [f"C{i}" for i in range(2000)]
    files = {"consts.py": "".join(f"{c} = 1\n" for c in constants),
             "main.py": "from consts import *\n" + "".join(f"{c}\n" for c in constants)}
    ring = {f"m{i}.py": "".join(f"from m{j} import *\n" for j in range(30) if j != i)
            for i in range(30)}
    ring["main.py"] = "from m0 import *\n" + "".join(f"nada_{i}\n" for i in range(200))
    start = time.perf_counter()

    assert len(signatures(files)) == 2000
    assert signatures(ring) == []
    assert time.perf_counter() - start < 10


def test_deleted_file_that_git_still_lists_is_not_there(tmp_path):
    write(tmp_path, {"viejo.py": "", "main.py": "import viejo\n"})
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True, capture_output=True)
    (tmp_path / "viejo.py").unlink()

    assert read_files(tmp_path, [], {".py"}).keys() == {"main.py"}


def test_asked_name_goes_first_and_the_folder_name_resolves(tmp_path):
    root = write(tmp_path / "tienda", {
        "__init__.py": "", "a.py": "def primero(): pass\ndef segundo(): pass\n",
        "main.py": "from tienda.a import primero, segundo\nprimero()\nsegundo()\n",
    })

    results = ProjectRetriever(root, "main.py").search_hybrid("¿Qué hace segundo?")

    found = [r.payload["section"] for r in results
             if r.payload.get("content_type") == "signature"]
    assert found == ["segundo", "primero"]


def assert_silent(files, path):
    """Ni firma, ni «no existe», ni fuera del proyecto."""
    found = tree(files).imports(path)
    assert signatures(files, path) == []
    assert not found.unresolved and not found.external and not found.files


SERVICES = {"a/src/config.py": "def leer(a): pass\n",
            "b/src/config.py": "def leer(b): pass\ndef solo_b(): pass\n"}


@pytest.mark.parametrize("statement", ["from config import leer, solo_b", "import config",
                                       "from config import *"])
def test_the_nearest_src_folder_wins(statement):
    call = "config.leer()" if statement == "import config" else "leer()"
    files = {**SERVICES, "b/tests/test_c.py": f"{statement}\n{call}\n"}

    assert [path for path, _ in signatures(files, "b/tests/test_c.py")] == ["b/src/config.py"]
    found = tree(files).imports("b/tests/test_c.py")
    assert found.files == ["b/src/config.py"] and not found.unresolved


@pytest.mark.parametrize("extra", [{}, {"a/src/util/x.py": "", "b/src/util/x.py": ""}],
                         ids=["módulos", "carpetas sin __init__"])
def test_two_src_folders_at_the_same_distance_are_not_guessed(extra):
    statement = "from util import x\nx()" if extra else "from config import leer\nleer()"

    assert_silent({**SERVICES, **extra, "tests/test_c.py": statement}, "tests/test_c.py")


@pytest.mark.parametrize("files, statement", [
    ({"app/logging.py": "", "app/api/rutas.py": None}, "from logging import getLogger"),
    ({"app/redis.py": "", "app/api/rutas.py": None}, "from redis import Redis"),
    ({"app/redis/x.py": "", "app/api/rutas.py": None}, "from redis import Redis"),
], ids=["estándar", "biblioteca", "carpeta"])
def test_a_file_in_a_folder_above_does_not_hide_a_library(files, statement):
    name = statement.split()[1]
    files = {**files, "app/api/rutas.py": f"{statement}\n{statement.split()[-1]}()\n"}

    found = tree(files).imports("app/api/rutas.py")

    assert signatures(files, "app/api/rutas.py") == []
    assert not found.unresolved and not found.files
    # Una carpeta sin __init__.py que no tiene lo que se pide no llega a ser una duda.
    assert (found.external, found.ambiguous) == (
        ([name], []) if "app/redis/x.py" in files else ([], [name]))


def test_doubtful_imports_are_named_as_such(tmp_path, capsys):
    write(tmp_path, {**SERVICES, "tests/test_c.py": "from config import leer\nleer()\n"})

    dependencies_cli.main(["tests/test_c.py", "--proyecto", str(tmp_path)])
    assert "Dudosas, pueden ser más de una cosa (no se siguen): config\n" in capsys.readouterr().out

    dependencies_cli.main(["a/src/config.py", "--proyecto", str(tmp_path)])
    assert "tests/test_c.py tiene import dudosos (config)" in capsys.readouterr().err

    results = ProjectRetriever(tmp_path, "tests/test_c.py").search_hybrid("¿Qué hace leer?")
    assert any("Could be more than one module (not followed): config" in r.content
               for r in results if r.payload.get("content_type") == "imports")


def test_a_file_above_is_not_certain_even_if_the_root_has_another():
    assert_silent({"config.py": "def leer(a): pass\n", "app/config.py": "def leer(b): pass\n",
                   "app/api/rutas.py": "from config import leer\nleer()\n"}, "app/api/rutas.py")


@pytest.mark.parametrize("folder", ["app/", "src/"])
def test_a_file_next_to_the_code_with_a_stdlib_name_is_not_certain(folder):
    assert_silent({f"{folder}logging.py": "def getLogger(): pass\n",
                   f"{folder}rutas.py": "from logging import getLogger\ngetLogger()\n"},
                  f"{folder}rutas.py")


REDIS = "from redis import Redis\ncliente = Redis()\n"


@pytest.mark.parametrize("init", [{}, {"app/__init__.py": ""}], ids=["sin __init__", "paquete"])
@pytest.mark.parametrize("neighbour, statement", [
    ({"app/celery.py": "from celery import Celery\napp = Celery()\n"},
     "from celery import shared_task"),
    ({"app/redis.py": "def conectar(): pass\n"}, "from redis import Redis"),
    ({"app/redis.py": "def conectar(): pass\n"}, "import redis\nredis.Redis()"),
    ({"app/redis.py": "def conectar(): pass\n"}, "import redis as r\nr.Redis()"),
    ({"app/redis.py": "def conectar(): pass\n"}, "from redis.asyncio import Redis"),
    ({"app/redis.py": "def conectar(): pass\n"}, "from redis import *\nRedis()"),
    ({"app/redis.py": REDIS}, "from redis import Redis\nRedis()"),
    ({"app/redis.py": REDIS}, "import redis"),
    ({"app/redis/__init__.py": REDIS}, "from redis import Redis\nRedis()"),
    ({"src/redis.py": "def conectar(): pass\n"}, "from redis import Redis"),
    ({"redis.py": REDIS}, "from redis import Redis\nRedis()"),
    ({"redis.py": "def conectar(): pass\n"}, "from redis.asyncio import Redis"),
    ({"app/redis.py": "from externo import *\n"}, "from redis import Redis"),
    ({"app/redis.py": "def f():\n    Redis = 1\n"}, "from redis import Redis"),
], ids=["celery", "from", "import", "alias", "submódulo", "todo", "la envuelve", "la envuelve, import",
        "la envuelve, paquete", "en src", "la envuelve, en la raíz", "submódulo, en la raíz",
        "estrella", "nombre local"])
def test_a_neighbour_without_what_is_asked_may_be_a_library(init, neighbour, statement):
    assert_silent({**init, **neighbour, "app/main.py": statement}, "app/main.py")
    assert tree({**init, **neighbour, "app/main.py": statement}).imports("app/main.py").ambiguous


@pytest.mark.parametrize("statement", ["from celery import Celery", "import celery",
                                       "from celery.schedules import crontab"])
@pytest.mark.parametrize("folder", ["", "app/", "src/"])
def test_a_module_that_imports_its_own_name_wants_the_library(statement, folder):
    found = tree({f"{folder}celery.py": statement}).imports(f"{folder}celery.py")

    assert found.external == ["celery"]
    assert not found.unresolved and not found.ambiguous


def test_a_module_with_its_own_name_sees_the_one_in_the_root():
    files = {"config.py": "def leer(): pass\n", "app/config.py": "from config import leer\n"}

    assert tree(files).imports("app/config.py").files == ["config.py"]
    assert_silent({**files, "app/config.py": "from config import otra\n"}, "app/config.py")


@pytest.mark.parametrize("folder", ["src/", "app/"])
@pytest.mark.parametrize("statement", ["from config import leer\nleer()",
                                       "import config\nconfig.leer()"])
def test_a_script_inside_a_package_sees_the_files_next_to_it(folder, statement):
    files = {f"{folder}__init__.py": "", f"{folder}config.py": "def leer(): pass\n",
             f"{folder}main.py": statement}

    assert [path for path, _ in signatures(files, f"{folder}main.py")] == [f"{folder}config.py"]
    assert tree(files).dependents(f"{folder}config.py") == [(f"{folder}main.py", 1)]


@pytest.mark.parametrize("neighbour", [
    "def iniciar():\n    global conexion\n    conexion = 1\n", "conexion = 1\ndef roto(:\n", None,
], ids=["global", "sintaxis", "no se lee"])
def test_a_neighbour_whose_names_are_not_plain_to_see(neighbour):
    found = tree({"app/estado.py": neighbour, "app/main.py": "from estado import conexion\n"}
                 ).imports("app/main.py")

    assert found.files + found.unread == ["app/estado.py"]
    assert not found.unresolved and not found.ambiguous


def test_an_unused_import_inside_a_package_does_not_prove_which_one_it_is():
    assert_silent({"app/__init__.py": "", "app/grpc/__init__.py": "",
                   "app/grpc/servicio.py": "import grpc\n"}, "app/grpc/servicio.py")


def test_code_in_the_root_sees_the_file_next_to_it():
    services = {"src/config/__init__.py": "def leer(a): pass\n",
                "web/src/config/__init__.py": "def leer(b): pass\n",
                "main.py": "from config import leer\nleer()\n"}

    assert [path for path, _ in signatures({**services, "config.py": "def leer(): pass\n"})
            ] == ["config.py"]
    assert_silent(services, "main.py")


def test_code_and_tests_inside_a_folder_without_init():
    files = {"backend/app/__init__.py": "", "backend/app/core/__init__.py": "from .modelos import *",
             "backend/app/core/config.py": "def leer(): pass\n",
             "backend/app/core/modelos.py": "def crear(): pass\ndef _oculta(): pass\n",
             "backend/tests/test_x.py": "from app.core.config import leer\n"
                                        "from app.core import crear\nleer(crear())\n",
             "backend/tests/test_y.py": "from app.core import _oculta\n"}

    assert [path for path, _ in signatures(files, "backend/tests/test_x.py")] == [
        "backend/app/core/config.py", "backend/app/core/modelos.py"]
    assert_silent(files, "backend/tests/test_y.py")


@pytest.mark.parametrize("files, statement, shown", [
    ({"config.py": "def leer(a): pass\n", "app/__init__.py": "", "app/config.py":
      "def leer(b): pass\n"}, "from config import leer\nleer()", []),
    ({"config.py": "def leer(a): pass\n", "app/config.py": "def otra(b): pass\n"},
     "from config import leer\nleer()", ["config.py"]),
    ({"config.py": "def otra(a): pass\n", "app/config.py": "def leer(b): pass\n"},
     "import config\nconfig.leer()", ["app/config.py"]),
    ({"src/tienda/precios.py": "def f(): pass\n", "app/tienda/otra.py": ""},
     "from tienda import precios\nprecios.f()", ["src/tienda/precios.py"]),
    ({"tienda/__init__.py": "", "app/tienda/precios.py": "def f(): pass\n"},
     "from tienda.precios import f\nf()", ["app/tienda/precios.py"]),
], ids=["los dos", "solo la raíz", "solo el de al lado", "carpetas sin __init__",
        "paquete sin el submódulo"])
def test_between_two_places_only_the_one_that_has_what_is_asked(files, statement, shown):
    files = {**files, "app/main.py": statement}

    assert [path for path, _ in signatures(files, "app/main.py")] == shown
    assert bool(tree(files).imports("app/main.py").ambiguous) == (not shown)


@pytest.mark.parametrize("folder, root_name", [("tienda/", ""), ("", "tienda")])
@pytest.mark.parametrize("init, shown", [
    ("from .tienda import abrir\n", ["tienda.py"]), ("def abrir(): pass\n", ["__init__.py"]),
    ("", ["tienda.py"]),
], ids=["reexporta", "define", "vacío"])
def test_a_module_named_like_its_package(folder, root_name, init, shown):
    graph = DependencyGraph({
        f"{folder}__init__.py": init, f"{folder}tienda.py": "def abrir(): pass\n",
        f"{folder}caja.py": "from tienda import abrir\nabrir()\n"}, root_name)

    assert [d.path for d in graph.used_definitions(f"{folder}caja.py")] == [
        f"{folder}{name}" for name in shown]


def test_a_root_file_with_a_stdlib_name_is_not_certain_from_a_folder():
    files = {"logging.py": "def propia(): pass\n", "main.py": "from logging import getLogger\n",
             "app/main.py": "from logging import getLogger\n"}

    assert tree(files).imports("main.py").unresolved
    assert_silent(files, "app/main.py")


@pytest.mark.parametrize("path", ["src/tienda/caja.py", "tests/test_x.py", "tools/x.py"])
def test_what_a_package_in_src_does_not_have_is_missing(path):
    files = {"src/tienda/__init__.py": "def f(): pass\n",
             path: "from tienda import f, inventada\nf()\n"}

    assert [p for p, _ in signatures(files, path)] == ["src/tienda/__init__.py"]
    assert tree(files).imports(path).unresolved == [
        "inventada (no está definido en src/tienda/__init__.py)"]


@pytest.mark.parametrize("files, path", [
    ({"a/src/telegram/__init__.py": ""}, "b/bot.py"),
    ({"src/telegram/__init__.py": ""}, "src/bot.py"),
    ({"src/__init__.py": "", "src/telegram/__init__.py": ""}, "tests/test_bot.py"),
], ids=["otro servicio", "dentro de src", "src es un paquete"])
def test_a_package_in_src_is_not_always_certain(files, path):
    assert_silent({**files, path: "from telegram import Bot\n"}, path)


def test_star_import_depends_on_the_submodules_in_all():
    files = {"pkg/__init__.py": "__all__ = ['precios', 'nada']\n", "pkg/precios.py": "",
             "main.py": "from pkg import *\n"}

    found = tree(files).imports("main.py")

    assert set(found.files) == {"pkg/__init__.py", "pkg/precios.py"} and not found.unresolved


@pytest.mark.parametrize("init", [
    "def __getattr__(name): pass\n", "globals()['otra'] = 1\n", "def roto(:\n",
    "from externo import *\n", "__all__ = ['precios']\n", "",
], ids=["__getattr__", "globals", "sintaxis", "estrella externa", "__all__", "vacío"])
@pytest.mark.parametrize("statement", [
    "from pkg import precios", "from pkg import *", "from api import precios",
], ids=["directo", "estrella", "por otra estrella"])
def test_submodules_that_exist_are_not_lost(init, statement):
    files = {"pkg/__init__.py": init, "pkg/precios.py": "def calcular(): pass\n",
             "api.py": "from pkg import *\n",
             "main.py": f"{statement}\nprecios.calcular()\n"}

    found = tree(files).imports("main.py")

    assert not found.unresolved
    direct = statement == "from pkg import precios"
    if direct or "__all__" in init and statement == "from pkg import *":
        assert [path for path, _ in signatures(files)] == ["pkg/precios.py"]
    if direct:
        assert "pkg/precios.py" in found.files


F = {"a.py": "def f(a): pass\n", "b.py": "def f(b): pass\n", "vacio.py": ""}
AFTER = "try:\n    from {0} import *\nexcept ImportError:\n    from b import f\n"


@pytest.mark.parametrize("files, shown", [
    ({"main.py": "from a import f\ndef g():\n    f = 0\n    def h():\n        nonlocal f\n"
                 "        f()\n    f()\n"}, []),
    ({"main.py": "def g():\n    from a import f\n    def h():\n        nonlocal f\n"
                 "        f = otra\n    f()\n"}, []),
    ({"main.py": "from a import f\ndef g():\n    def h():\n        global f\n    f = 0\n"
                 "    f()\n"}, []),
    ({"main.py": "from a import f\ndef g():\n    global f\n    if x:\n        from b import f\n"
                 "    f()\n"}, []),
    ({"main.py": AFTER.format("a") + "f()\n"}, []),
    ({"main.py": AFTER.format("externo") + "f()\n"}, []),
    ({"main.py": AFTER.format("vacio") + "f()\n"}, ["def f(b):"]),
    ({"main.py": "from a import f\nfrom c import *\nf()\n",
      "c.py": "if x:\n    def f(c): pass\n"}, []),
    ({"main.py": "from a import f\nif x:\n    from b import *\nf()\n"}, []),
    ({"main.py": "from a import f\nif x:\n    from vacio import *\nf()\n"}, ["def f(a):"]),
    ({"main.py": "from a import f\nfrom b import *\nif x:\n    from a import f\nf()\n"}, []),
    ({"main.py": "if x:\n    from b import f\nfrom a import *\nif y:\n    from b import f\n"
                 "f()\n"}, []),
    ({"main.py": "from a import *\nfrom grande import *\nf()\n", "grande.py": None}, []),
    ({"main.py": "from a import *\nfrom dyn import *\nf()\n", "dyn.py": "globals().update(x)\n"},
     []),
    ({"main.py": "from grande import *\nfrom a import *\nf()\n", "grande.py": None},
     ["def f(a):"]),
    ({"main.py": "class C:\n    if x:\n        from a import f\n    g = f()\n"
                 "from b import f\n"}, []),
    ({"main.py": "from a import f\ndel f\nf()\n"}, []),
    ({"main.py": "try:\n    from a import f\nexcept ImportError:\n    f = None\nf()\n"},
     ["def f(a):"]),
    ({"main.py": "from m import f\nf()\n",
      "m.py": "try:\n    from a import f\nexcept ImportError:\n    f = None\n"}, ["def f(a):"]),
], ids=["nonlocal", "nonlocal que reasigna", "global de otra función", "global con import condicional",
        "alternativa tras estrella",
        "alternativa tras estrella externa", "estrella sin el nombre", "estrella condicional dentro",
        "estrella condicional", "estrella condicional sin el nombre", "estrella antes del condicional",
        "estrella entre dos",
        "estrella ilegible", "estrella opaca", "ilegible antes", "clase condicional", "del",
        "alternativa None", "alternativa None reexportada"])
def test_doubtful_bindings(files, shown):
    assert [text.split("\n")[0] for _, text in signatures({**F, **files})] == shown


@pytest.mark.parametrize("name", ["__doc__", "__name__", "__file__", "__path__"])
def test_names_every_module_has_are_not_said_to_be_missing(name):
    project = tree({"pkg/__init__.py": "", "main.py": f"from pkg import {name}\n"})

    assert not project.imports("main.py").unresolved


@pytest.mark.parametrize("statement, label", [
    ("from .sub import x", ".sub.x"), ("from ..app.sub import x", "..app.sub.x"),
    ("from . import x", ".x"),
])
def test_unresolved_relative_names_keep_the_dot(statement, label):
    found = tree({"app/sub/y.py": "", "app/main.py": statement}).imports("app/main.py")

    assert found.unresolved == [label]


def test_names_assigned_together_show_the_line_once():
    files = {"m.py": "A, B, C = range(3)\n", "main.py": "from m import A, B, C\nA, B, C\n"}

    assert signatures(files) == [("m.py", "A, B, C = range(3)")]


def test_prompt_signatures_use_the_room_left_by_the_manuals_budget(tmp_path):
    results = shop_of(tmp_path, lines=40)
    code = sum(c.tokens for c in build_context(plain(results), len, 3000))
    config = GenerationConfig(max_context_tokens=8000, max_new_tokens=100,
                              max_rag_tokens=code, max_history_tokens=0)

    parts = build_prompt(system_prompt="sys", question="q", history=[], results=results,
                         count_tokens=len,
                         count_messages=lambda m: sum(len(x["content"]) for x in m), config=config)

    used = sum(c.tokens for c in parts.context_chunks)
    assert used > config.max_rag_tokens and parts.prompt_tokens <= 7900
    assert any(c.source == "ayuda.py" for c in parts.context_chunks)


@pytest.mark.parametrize("spare", [0, 100, 300])
def test_signatures_do_not_go_past_the_room(tmp_path, spare):
    results = shop_of(tmp_path)
    code = sum(c.tokens for c in build_context(plain(results), len, 3000))

    chunks = build_context(results, len, 3000, room=code + spare)

    assert sum(c.tokens for c in chunks) <= code + spare
