"""TypeScript y JavaScript: cómo se trocean, qué importan y qué se cuenta de ello al modelo."""
import subprocess
import time

import pytest

from src import dependencies_cli
from src.project import ProjectRetriever
from src.typescript_dependencies import TypeScriptGraph
from src.typescript_splitter import split

PRICES = """/** El precio con impuestos.
 *
 * Detalle largo.
 */
export function calcular(precio: number,
                         iva: number = 0.21): number {
  return precio * (1 + iva); // cuerpo
}
"""


def write(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def graph(files, root=None):
    return TypeScriptGraph(files, root)


def used(files, path="main.ts", lines=None):
    return {d.name: d for d in graph(files).used_definitions(path, lines)}


def signatures(files, path="main.ts", lines=None):
    return [(d.path, d.signature().split("\n")[0])
            for d in graph(files).used_definitions(path, lines)]


# --- troceado ---

def test_functions_components_types_and_methods_are_their_own_fragments():
    code = """import React from "react";

export interface Props { nombre: string }
export type Id = string;
enum Estado { Pagado }
export const Saludo = ({ nombre }: Props) => <p>{nombre}</p>;
export const Caja = memo(forwardRef((props, ref) => <div ref={ref} />));
export default function App() { return <Saludo nombre="a" />; }
export class Cesta {
  total(): number { return 1; }
}
"""

    chunks = {c["section"]: c for c in split("app.tsx", code)}

    assert list(chunks)[:-1] == ["Props", "Id", "Estado", "Saludo", "Caja", "App", "Cesta",
                                 "Cesta.total"]
    assert chunks["Cesta.total"]["parent"] == "Cesta"
    assert chunks["App"]["content"].startswith("export default function App")
    assert chunks["module_root"]["content"] == 'import React from "react";'


@pytest.mark.parametrize("name", ["a.ts", "a.js", "a.jsx", "a.tsx"])
def test_every_extension_is_split(name):
    assert [c["section"] for c in split(name, "const f = () => 1;\nfunction g() {}\n")] == ["f", "g"]


def test_broken_empty_and_very_nested_code_is_still_split():
    assert split("a.ts", "") == []
    assert split("a.ts", "function f( {\n  zanahoria\n")
    assert split("a.js", "const x = " + "[" * 5000 + "]" * 5000 + ";\nfunction f() {}\n")


# --- import ---

@pytest.mark.parametrize("statement, call", [
    ('import { calcular } from "./precios";', "calcular(1)"),
    ('import { calcular as c } from "./precios.js";', "c(1)"),
    ('import * as p from "./precios";', "p.calcular(1)"),
    ('import type { calcular } from "./precios";', "let f: typeof calcular;"),
    ('const { calcular } = require("./precios");', "calcular(1)"),
    ('const { calcular: c } = await import("./precios");', "c(1)"),
    ('const p = require("./precios");', "p.calcular(1)"),
    ('import p = require("./precios");', "p.calcular(1)"),
    ('import { calcular } from "./barril";', "calcular(1)"),
    ('import { otro as calcular } from "./barril";', "calcular(1)"),
    ('import * as b from "./barril";', "b.p.calcular(1)"),
], ids=["con nombre", "alias y .js", "espacio de nombres", "type", "require", "import()",
        "require entero", "import = require", "export *", "export as", "export * as"])
def test_every_way_of_importing_reaches_the_definition(statement, call):
    files = {"precios.ts": PRICES,
             "barril.ts": 'export * from "./precios";\nexport * as p from "./precios";\n'
                          'export { calcular as otro } from "./precios";\n',
             "main.ts": f"{statement}\n{call}\n"}

    definition = used(files)["calcular"]

    assert definition.path == "precios.ts"
    assert graph(files).dependencies("main.ts")[0][0] in ("precios.ts", "barril.ts")


def test_signature_has_the_description_but_not_the_body():
    definition = used({"precios.ts": PRICES,
                       "main.ts": 'import { calcular } from "./precios";\ncalcular'})["calcular"]

    assert definition.signature() == (
        "/** El precio con impuestos. */\n"
        "export function calcular(precio: number,\n                         iva: number = 0.21): number")
    assert "// cuerpo" in definition.body and definition.body.startswith("export function")
    assert (definition.start_line, definition.end_line) == (5, 8)


@pytest.mark.parametrize("module, shown", [
    ("export default function f(a) {}", "export default function f(a)"),
    ("function f(a) {}\nexport default f;", "function f(a)"),
    ("export default (a) => a;", "export default (a) => …"),
    ("const f = (a) => a;\nexport default memo(f);", "const f = (a) => …"),
    ("export default React.memo(function f(a) { return 1; });",
     "export default React.memo(function f(a) …"),
    ("export default class { total() {} }", "export default class {"),
    ("export default conectar(estado)(Vista);", None),
], ids=["función", "nombre", "flecha", "memo", "memo en línea", "clase sin nombre", "otro envoltorio"])
def test_default_export(module, shown):
    files = {"m.tsx": module, "main.ts": 'import x from "./m";\nx()\n'}

    assert [text for _, text in signatures(files)] == ([shown] if shown else [])


def test_wrapped_components_types_interfaces_and_enums():
    files = {
        "ui.tsx": "export interface Props { n: number }\nexport type Id = string;\n"
                  "export enum Estado { Pagado }\n"
                  "export const Caja = forwardRef((p: Props, ref) => {\n  return <div />;\n});\n",
        "main.tsx": 'import { Caja, Props, Id, Estado } from "./ui";\n'
                    "const f = (p: Props, i: Id) => <Caja e={Estado.Pagado} />;\n",
    }

    found = {name: d.signature() for name, d in used(files, "main.tsx").items()}

    assert found == {
        "Props": "export interface Props { n: number }",
        "Id": "export type Id = string;",
        "Estado": "export enum Estado { Pagado }",
        "Caja": "export const Caja = forwardRef((p: Props, ref) => …",
    }


def test_class_members_used_even_if_inherited():
    files = {
        "base.ts": "export class Base {\n  guardar(): void {}\n}\n",
        "cesta.ts": 'import { Base } from "./base";\n'
                    "export class Cesta extends Base {\n  lineas: number[] = [];\n"
                    "  constructor(private n: number) { super(); }\n"
                    "  total(): number { return 1; }\n  vaciar() {}\n  private oculto() {}\n}\n",
        "main.ts": 'import { Cesta } from "./cesta";\nconst c = new Cesta(1);\n'
                   "c.total(); c.guardar();\n",
    }

    found = used(files)

    text = found["Cesta"].signature()
    assert "lineas: number[] = []" in text and "constructor(private n: number)" in text
    assert "total(): number" in text and "return 1" not in text
    assert "// other members: vaciar" in text and "oculto" not in text
    assert "guardar(): void" in found["Base"].signature()


def test_overloads_show_the_declared_signatures():
    files = {"m.ts": "export function f(a: number): void;\nexport function f(a: string): void;\n"
                     "export function f(a: any) {}\n",
             "main.ts": 'import { f } from "./m";\nf(1)\n'}

    assert used(files)["f"].signature() == ("export function f(a: number): void;\n"
                                            "export function f(a: string): void;")


@pytest.mark.parametrize("files, name", [
    ({"a/index.ts": "", "main.ts": 'import "./a";'}, "a/index.ts"),
    ({"a.tsx": "", "a/index.ts": "", "main.ts": 'import "./a";'}, "a.tsx"),
    ({"a/index.jsx": "", "main.ts": 'import "./a/";'}, "a/index.jsx"),
    ({"a.d.ts": "", "a.js": "", "main.ts": 'import "./a";'}, "a.js"),
    ({"a.d.ts": "", "main.ts": 'import "./a";'}, "a.d.ts"),
    ({"a.tsx": "", "main.ts": 'export * from "./a.jsx";'}, "a.tsx"),
    ({"a.ts": "", "main.ts": 'const x = require(`./a`);'}, "a.ts"),
    ({"index.ts": "", "x/main.ts": 'import "..";'}, "index.ts"),
])
def test_relative_specifiers(files, name):
    main = next(p for p in files if p.endswith("main.ts"))

    assert graph(files).imports(main).files == [name]


def test_external_unresolved_and_unread(tmp_path):
    files = {
        "src/main.ts": 'import React from "react";\nimport fs from "node:fs";\n'
                       'import a from "@org/ui/boton";\nimport "./estilos.css";\nimport "./nada";\n'
                       'import { inventada } from "./m";\nimport x from "../../fuera";\n'
                       'import s from "./secreto";\nimport(nombre);\nrequire("./" + x);\n',
        "src/m.ts": "export const real = 1;\n",
        "src/secreto.ts": None,
        "src/estilos.css": "",
    }
    write(tmp_path, {k: v for k, v in files.items() if v is not None})

    found = graph({k: v for k, v in files.items() if not k.endswith(".css")}, tmp_path
                  ).imports("src/main.ts")

    assert found.external == ["react", "node:fs", "@org/ui", "../../fuera"]
    assert found.unresolved == ["./nada", "inventada (no está definido en src/m.ts)"]
    assert found.unread == ["src/estilos.css", "src/secreto.ts"]
    assert found.files == ["src/m.ts"]


@pytest.mark.parametrize("module", [
    "module.exports = crear();", "exports[nombre] = 1;", "Object.assign(module.exports, x);",
    'export * from "externa";', "export = x;\n", "var Tk = 1;", "export function roto( {",
    "", "export const a = 1, { Tk } = x;", "export namespace Tk.sub {}", "export const a = 1;\nexports[nombre] = 1;",
], ids=["cjs llamada", "cjs índice", "assign", "estrella externa", "export =", "global",
        "con errores", "vacío", "desestructurado", "namespace punteado", "mezcla con cjs"])
def test_names_that_cannot_be_known_are_not_said_to_be_missing(module):
    files = {"compat.js": module, "main.ts": 'import { Tk } from "./compat";\nTk()\n'}

    assert not graph(files).imports("main.ts").unresolved
    assert signatures(files) == []


ONE = {"a.ts": "export function f(a) {}\n", "b.ts": "export function f(b) {}\n"}


@pytest.mark.parametrize("files", [
    {"main.ts": 'import { f } from "./m";\nf()', "m.ts": 'export * from "./a";\nexport * from "./b";', **ONE},
    {"main.ts": 'import { f } from "./a";\nfunction g(f) { f(); }', **ONE},
    {"main.ts": 'import { f } from "./a";\nfunction g() { const f = otra; f(); }', **ONE},
    {"main.ts": 'import { f } from "./a";\nfunction g({ f }) { return f(); }', **ONE},
    {"main.ts": 'import { f } from "./a";\n[].map(f => f());', **ONE},
    {"main.ts": 'import { f } from "./a";\ntry {} catch (f) { f(); }', **ONE},
    {"main.ts": 'import { f } from "./a";\nfor (const f of x) f();', **ONE},
    {"main.ts": 'import { f } from "./m";\nf()', "m.ts": "export var f = 1;\nexport var f = 2;"},
    {"main.ts": 'import { f } from "./m";\nf()', "m.ts": "export let f = null;\nf = otra;"},
    {"main.ts": 'import { f } from "./m";\nf()', "m.ts": "export const { f } = x;"},
    {"main.ts": 'import { f } from "./m";\nf()', "m.ts": 'export { f } from "./m";'},
], ids=["dos estrellas", "parámetro", "local", "desestructurado", "flecha", "catch", "for",
        "redeclarada", "reasignada", "desestructurada al exportar", "ciclo"])
def test_never_the_signature_of_another_thing(files):
    assert signatures(files) == []


@pytest.mark.parametrize("files, shown", [
    ({"m.js": "function f(a) {}\nmodule.exports = f;\nmodule.exports = envolver(f);\n"}, []),
    ({"m.js": 'const f = require("./a");\nmodule.exports = f;\n',
      "a.js": "module.exports = function (a) {};\n"}, []),
    ({"m.js": 'const { f } = require("./a");\nmodule.exports = { f };\n', **ONE},
     [("a.ts", "export function f(a)")]),
], ids=["exportado dos veces", "require sin función con nombre", "require reexportado"])
def test_commonjs_reexports(files, shown):
    main = 'const f = require("./m");\nf()\n' if len(files) < 3 else 'const { f } = require("./m");\nf()\n'

    assert signatures({**files, "main.js": main}, "main.js") == shown


def test_an_html_tag_is_not_an_import():
    files = {"a.ts": "export function button() {}\n",
             "main.tsx": 'import { button } from "./a";\nconst x = <button>a</button>;\n'}

    assert signatures(files, "main.tsx") == []


def test_class_merged_with_an_interface():
    files = {"m.ts": "export class A { n = 1 }\nexport interface A { m: string }\n",
             "main.ts": 'import { A } from "./m";\nnew A()\n'}

    assert used(files)["A"].signature() == ("export class A {\n  n = 1\n}\n"
                                            "export interface A { m: string }")


def test_local_require_counts_only_there():
    files = {"main.ts": 'function uno() {\n  const { f } = require("./a");\n  f();\n}\n'
                        'function dos() {\n  const { f } = require("./b");\n  f();\n}\n', **ONE}

    assert [p for p, _ in signatures(files, lines=[(1, 4)])] == ["a.ts"]
    assert [p for p, _ in signatures(files, lines=[(5, 8)])] == ["b.ts"]


def test_cycles_depth_and_dependents():
    project = graph({"a.ts": 'import "./b";', "b.ts": 'export * from "./c";',
                     "c.ts": 'export * from "./a";\nexport * from "./b";',
                     "d.js": 'require("./a");', "main.ts": 'import { x } from "./b";\nx'})

    assert project.dependencies("a.ts") == [("b.ts", 1), ("c.ts", 2)]
    assert project.dependencies("a.ts", depth=1) == [("b.ts", 1)]
    assert project.dependents("a.ts") == [("c.ts", 1), ("d.js", 1), ("b.ts", 2), ("main.ts", 3)]
    assert project.used_definitions("main.ts") == []


def test_file_with_errors_is_followed_but_not_quoted():
    files = {"roto.ts": 'import { f } from "./m";\nexport function g( {\n',
             "m.ts": "export function f() {}\n",
             "main.ts": 'import { g } from "./roto";\ng()\n'}
    project = graph(files)

    assert project.dependencies("main.ts") == [("roto.ts", 1), ("m.ts", 2)]
    assert project.used_definitions("main.ts") == []
    assert project.broken == {"roto.ts"}


def test_very_nested_files_do_not_stop_the_analysis():
    deep = "export const x = " + "[" * 20_000 + "]" * 20_000 + ";\nexport function f() {}\n"

    assert signatures({"m.ts": deep, "main.ts": 'import { f, x } from "./m";\nf(x)\n'})


# --- tsconfig ---

def resolved(files, path="src/main.ts"):
    return graph(files).imports(path)


TSCONFIG = """{
  // comentario
  "compilerOptions": {
    /* otro */
    "baseUrl": "./src",
    "paths": { "@/*": ["*"], "@ui/*": ["nada/*", "ui/*",], "config": ["app/config.ts"], },
  },
}
"""


def test_paths_and_base_url_with_comments_and_trailing_commas():
    files = {"tsconfig.json": TSCONFIG, "src/ui/boton.tsx": "", "src/util.ts": "",
             "src/app/config.ts": "",
             "src/main.ts": 'import "@/util";\nimport "@ui/boton";\nimport "config";\n'
                            'import "ui/boton";\nimport "react";\nimport "@/nada";\n'}

    found = resolved(files)

    assert found.files == ["src/util.ts", "src/ui/boton.tsx", "src/app/config.ts"]
    assert found.external == ["react"] and found.ambiguous == ["@/nada"]
    assert not found.unresolved


def test_extends_and_the_nearest_tsconfig_in_a_monorepo():
    files = {
        "base.json": '{"compilerOptions": {"paths": {"@/*": ["./comun/*"]}}}',
        "comun/x.ts": "",
        "apps/web/tsconfig.json": '{"extends": "../../base"}',
        "apps/api/tsconfig.json": '{"extends": ["@tsconfig/node20", "../../base.json"],'
                                  ' "compilerOptions": {"paths": {"@/*": ["./src/*"]}}}',
        "apps/api/src/x.ts": "",
        "apps/web/main.ts": 'import "@/x";', "apps/api/src/main.ts": 'import "@/x";',
    }

    assert resolved(files, "apps/web/main.ts").files == ["comun/x.ts"]
    assert resolved(files, "apps/api/src/main.ts").files == ["apps/api/src/x.ts"]


def test_paths_in_a_referenced_tsconfig():
    files = {"tsconfig.json": '{"files": [], "references": [{"path": "./tsconfig.app.json"},'
                              ' {"path": "./tsconfig.node.json"}]}',
             "tsconfig.app.json": '{"compilerOptions": {"paths": {"@/*": ["./src/*"]}}}',
             "tsconfig.node.json": "{}",
             "src/x.ts": "", "src/main.ts": 'import "@/x";'}

    assert resolved(files).files == ["src/x.ts"]


@pytest.mark.parametrize("config", [
    {}, {"tsconfig.json": "{ roto"}, {"tsconfig.json": None},
    {"tsconfig.json": '{"extends": "../fuera.json"}'},
    {"tsconfig.json": '{"extends": "./tsconfig.json"}'},
    {"tsconfig.json": "[1]"}, {"tsconfig.json": "[" * 100_000},
    {"tsconfig.json": '{"compilerOptions": {"paths": {"@/*": 1}, "baseUrl": 2}}'},
], ids=["sin tsconfig", "roto", "no se lee", "extends fuera", "ciclo", "lista", "anidado",
        "tipos raros"])
def test_an_alias_that_cannot_be_known_is_not_said_to_be_external(config):
    found = resolved({**config, "src/x.ts": "", "src/main.ts": 'import "@/x";'})

    assert found.ambiguous == ["@/x"] and not found.external and not found.unresolved


def test_packages_of_the_project_and_same_name_libraries_are_doubtful():
    files = {"tsconfig.json": '{"compilerOptions": {"baseUrl": "."}}',
             "package.json": '{"dependencies": {"redis": "1"}}',
             "packages/comun/package.json": '{"name": "@org/comun"}',
             "redis.ts": "", "path.ts": "",
             "main.ts": 'import "redis";\nimport "path";\nimport "@org/comun/x";\nimport "#interno";'}

    found = resolved(files, "main.ts")

    assert found.ambiguous == ["redis", "path", "@org/comun/x", "#interno"] and not found.files


def test_node_modules_is_never_read(tmp_path):
    write(tmp_path, {"node_modules/lib/index.ts": "export const zanahoria = 1;\n",
                     "main.ts": 'import { zanahoria } from "./node_modules/lib";\nzanahoria\n'})
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)

    results = ProjectRetriever(tmp_path, "main.ts").search_hybrid("zanahoria")

    assert {r.payload["source"] for r in results} == {"main.ts", "importaciones de main.ts"}


# --- el proyecto y la orden ---

@pytest.fixture
def mixed(tmp_path):
    return write(tmp_path, {
        "tienda/precios.py": "def calcular(precio):\n    return precio  # zanahoria\n",
        "tienda/main.py": "from tienda.precios import calcular\n\n"
                          "def cerrar():\n    return calcular(1)  # zanahoria\n",
        "web/tsconfig.json": '{"compilerOptions": {"paths": {"@/*": ["./*"]}}}',
        "web/precios.ts": PRICES,
        "web/carrito.tsx": 'import { calcular } from "@/precios";\nimport React from "react";\n\n'
                           "export const Carrito = () => <p>{calcular(1)} zanahoria</p>;\n",
        "web/secrets.ts": "export const CLAVE = 'no-leer';\n",
    })


def test_context_of_a_mixed_project(mixed):
    results = ProjectRetriever(mixed).search_hybrid("zanahoria cerrar Carrito")

    found = {(r.payload["content_type"], r.payload["source"], r.payload.get("language"))
             for r in results}
    assert ("signature", "tienda/precios.py", "python") in found or (
        "code", "tienda/precios.py", "python") in found
    assert ("signature", "web/precios.ts", "typescript") in found or (
        "code", "web/precios.ts", "typescript") in found
    assert any(r.payload["content_type"] == "imports" and "react" in r.content for r in results)
    assert all("no-leer" not in r.content for r in results)


def test_signature_of_a_typescript_import_reaches_the_context(mixed):
    results = ProjectRetriever(mixed, "web/carrito.tsx").search_hybrid("Carrito")

    assert results[0].payload["source"] == "web/carrito.tsx"
    [signature] = [r for r in results if r.payload["content_type"] == "signature"]
    assert signature.payload["source"] == "web/precios.ts" and "// cuerpo" not in signature.content


def test_command_shows_both_directions(mixed, capsys):
    dependencies_cli.main(["web/precios.ts", "--proyecto", str(mixed)])

    assert "Dependen de él:\n  web/carrito.tsx\n" in capsys.readouterr().out

    dependencies_cli.main(["web/carrito.tsx", "--proyecto", str(mixed)])
    out = capsys.readouterr().out
    assert "Depende de:\n  web/precios.ts\n" in out and "no se leen): react" in out


def test_git_ignored_tsconfig_is_not_read(mixed):
    write(mixed, {".gitignore": "tsconfig.json\n"})
    subprocess.run(["git", "-C", str(mixed), "init"], check=True, capture_output=True)

    results = ProjectRetriever(mixed, "web/carrito.tsx").search_hybrid("Carrito")

    assert not [r for r in results if r.payload["content_type"] == "signature"]


def test_minified_files_are_not_searched(tmp_path):
    write(tmp_path, {"lib.min.js": "var zanahoria=1;\n"})

    assert not ProjectRetriever(tmp_path).search_hybrid("zanahoria")


def test_a_thousand_files_stay_fast(tmp_path):
    files = {f"m{i}.ts": f'import {{ f{i + 1} }} from "./m{i + 1}";\n'
                         f"export function f{i}() {{ return f{i + 1}(); }}\n" for i in range(1000)}
    files["m1000.ts"] = "export function f1000() {}\n"
    project = graph(files)
    start = time.perf_counter()

    assert len(project.dependencies("m0.ts")) == 1000
    assert len(project.dependents("m1000.ts")) == 1000
    assert time.perf_counter() - start < 20
