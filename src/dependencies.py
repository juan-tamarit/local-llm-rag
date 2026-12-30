"""De qué depende cada archivo Python de un proyecto, según sus `import`.

Trabaja sobre los textos que le dan: no abre archivos y nunca importa ni ejecuta código.
No imita todo Python: cuando no se puede saber con seguridad a qué se refiere un nombre,
ni se enseña una firma ni se dice que no existe.
"""
import ast
import copy
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from typing import NamedTuple

MAX_SIGNATURE_CHARS = 800
MAX_CLASS_ATTRIBUTES = 20
MAX_VALUE_CHARS = 60
_DOTTED_NAME = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*")
_LINE_DEFINITION = re.compile(r"^\s*(?:(?:async\s+)?(?:def|class)\s+(\w+)|(\w+)\s*=(?!=))", re.M)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DEFINITIONS = (*_FUNCTIONS, ast.ClassDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_BLOCKS = (ast.stmt, ast.excepthandler, ast.match_case)


@dataclass
class Imports:
    """Lo que importa un archivo."""
    files: list[str] = field(default_factory=list)       # del proyecto
    external: list[str] = field(default_factory=list)    # de fuera, o no encontrado
    unresolved: list[str] = field(default_factory=list)  # deberían estar en el proyecto y no están
    ambiguous: list[str] = field(default_factory=list)   # pueden ser más de una cosa
    unread: list[str] = field(default_factory=list)      # están, pero no se pueden leer


class Symbol(NamedTuple):
    """Lo que significa un nombre. `kind`: "definition" (en `path`), "module", "import" (es
    `module.name`, aún sin seguir), "missing", "unknown" (existe, pero no se sabe qué es) o
    "hidden" (nada de lo que se ve lo liga, pero puede existir)."""
    kind: str
    path: str = ""
    module: str = ""
    name: str = ""
    node: ast.stmt | None = None


UNKNOWN = Symbol("unknown")
HIDDEN = Symbol("hidden")
MISSING = Symbol("missing")


class Target(NamedTuple):
    """A qué se refiere un `import`: el módulo del proyecto o, si no lo hay, si debería haberlo."""
    module: str | None
    label: str
    internal: bool = False
    ambiguous: bool = False  # puede ser más de una cosa: no se elige ninguna


class Binding(NamedTuple):
    """Lo que liga una sentencia. `source`: el `Symbol` de un nombre o, en un `import *`, el
    archivo del que trae (None: no se sabe). `sure`: se ejecuta seguro."""
    position: int
    source: Symbol | str | None
    sure: bool


@dataclass
class Names:
    """Los nombres de un módulo o de un bloque: el último que los define y en qué posición."""
    names: dict[str, Binding] = field(default_factory=dict)
    stars: list[Binding] = field(default_factory=list)
    opaque: bool = False  # puede tener nombres que no se ven en el texto
    position: int = 0

    def bind(self, name: str, symbol: Symbol, conditional: bool = False) -> None:
        previous = self.names.get(name)
        # Sigue siendo seguro que existe si ya lo era y ningún `import *` lo ha podido cambiar.
        sure = not conditional or bool(
            previous and previous.sure
            and not (self.stars and self.stars[-1].position > previous.position))
        if conditional and previous and previous.source != symbol:
            symbol = UNKNOWN
        self.names[name] = Binding(self.position, symbol, sure)

    def star(self, source: str | None, conditional: bool) -> None:
        self.stars.append(Binding(self.position, source, not conditional))


@dataclass
class Definition:
    path: str
    name: str
    start_line: int
    end_line: int
    body: str
    node: ast.stmt
    used: set[str]  # atributos que usa el código preguntado

    def signature(self, shown: list[tuple[int, int]] = ()) -> str | None:
        """La declaración sin el cuerpo, sin repetir las líneas `shown`; None si no queda nada."""
        def is_shown(node) -> bool:
            return any(start <= _first_line(node) and node.end_lineno <= end for start, end in shown)

        overlapping = any(a <= self.end_line and self.start_line <= b for a, b in shown)
        if overlapping and (is_shown(self.node) or not isinstance(self.node, ast.ClassDef)):
            return None
        try:
            if not isinstance(self.node, ast.ClassDef):
                text = ast.unparse(_without_body(self.node) if isinstance(self.node, _FUNCTIONS)
                                   else self.node)
            else:
                members, others = _class_members(self.node, self.used, is_shown)
                if overlapping and not members:
                    return None
                text = ast.unparse(_without_body(self.node, members))
                if others:
                    text += f"\n    # other members: {', '.join(others)}"
        except (RecursionError, MemoryError):
            return None
        if len(text) > MAX_SIGNATURE_CHARS:
            text = text[:MAX_SIGNATURE_CHARS] + " …"
        return text


class DependencyGraph:
    """`sources`: ruta relativa (con `/`) de cada archivo Python -> texto, o None si no se lee."""

    def __init__(self, sources: dict[str, str | None], root_name: str = ""):
        self.sources = sources
        self.root_name = root_name
        self.broken: set[str] = set()  # archivos que no se han podido analizar
        self.ambiguous: dict[str, list[str]] = {}  # archivo -> sus import dudosos ya vistos
        self._trees: dict[str, ast.Module | None] = {}
        self._tables: dict[str, Names | None] = {}
        self._public: dict[str, set[str] | None] = {}
        self._found: dict[tuple[str, str], Symbol | None] = {}
        self._bound: dict[str, set[str]] = {}
        self._used: dict[str, dict[str, set[str]]] = {}
        self._imports: dict[str, list[ast.Import | ast.ImportFrom]] = {}
        self._wrappers: dict[str, bool] = {}
        self._lines: dict[str, list[str]] = {}
        # Módulo ("tienda/precios") -> archivo; None en las carpetas sin __init__.py.
        self._modules: dict[str, str | None] = {}
        for path in sorted(sources):
            folders = path.split("/")[:-1]
            for depth in range(1, len(folders) + 1):
                self._modules.setdefault("/".join(folders[:depth]), None)
            module = path[:-len(".py")]
            if module.split("/")[-1] == "__init__":
                self._modules["/".join(folders)] = path  # el paquete gana al módulo homónimo
            elif not self._modules.get(module):
                self._modules[module] = path
        self._packages = {m for m, f in self._modules.items() if f and f.endswith("__init__.py")}
        self._source_folders = [m for m in self._modules if m.split("/")[-1] == "src"]

    # --- consultas ---

    def imports(self, path: str) -> Imports:
        """Las dependencias directas de un archivo."""
        found = Imports()
        for node in self._import_nodes(path):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = self._resolve(path, alias)
                    if target.module is None or not self._modules.get(target.module):
                        self._add_missing(found, target)
                    else:
                        self._add_file(found, path, target.module)
                continue
            target = self._resolve(path, node)
            if target.module is None:
                self._add_missing(found, target)
                continue
            file = self._modules.get(target.module)
            for alias in node.names:
                if alias.name == "*":
                    for submodule in self._star_submodules(target.module):
                        self._add_file(found, path, submodule)
                symbol = None if alias.name == "*" else self._lookup(target.module, alias.name)
                if symbol and symbol.kind == "module" and symbol.module == _join(
                        target.module, alias.name):
                    self._add_file(found, path, symbol.module)
                elif file:
                    self._add_file(found, path, target.module)
                    if symbol == MISSING:
                        found.unresolved.append(f"{alias.name} (no está definido en {file})")
                elif node.level:
                    dot = "" if target.label.endswith(".") else "."
                    found.unresolved.append(target.label + dot + alias.name)
                else:
                    found.external.append(target.label.split(".")[0])
        for values in (found.files, found.external, found.unresolved, found.ambiguous,
                       found.unread):
            values[:] = dict.fromkeys(values)
        if found.ambiguous:
            self.ambiguous[path] = found.ambiguous
        return found

    def dependencies(self, path: str, depth: int | None = None) -> list[tuple[str, int]]:
        """Los archivos de los que depende, cada uno con la distancia a la que está."""
        return _walk_levels(path, lambda p: self.imports(p).files, depth)

    def dependents(self, path: str, depth: int | None = None) -> list[tuple[str, int]]:
        """Los archivos que dependen de él, directa o indirectamente."""
        importers: dict[str, list[str]] = {}
        for other in sorted(self.sources):
            for target in self.imports(other).files:
                importers.setdefault(target, []).append(other)
        return _walk_levels(path, lambda p: importers.get(p, []), depth)

    def used_definitions(self, path: str, lines: list[tuple[int, int]] | None = None
                         ) -> list[Definition]:
        """Lo definido en otros archivos que usa el código de `path` (o solo esas líneas),
        en el orden en que aparece."""
        references, attributes = self._references(path, lines)
        found: dict[tuple[str, ast.stmt], Definition] = {}
        for reference, local in references:
            first, *rest = reference.split(".")
            symbol = self._follow(local or self._find(path, first), rest)
            if symbol.kind == "definition" and symbol.path != path:
                self._describe(found, symbol, attributes)
        return list(found.values())

    # --- a qué se refiere un import ---

    def _resolve(self, path: str, node: ast.alias | ast.ImportFrom) -> Target:
        """Qué se decide con los candidatos a ser lo que importa `node` (`import a.b` o `from a.b
        import c`): se sigue el único que tiene lo que se pide y solo se niega lo que se busca en
        un sitio seguro; lo demás es dudoso."""
        folders = path.split("/")[:-1]
        dotted, level = (node.name, 0) if isinstance(node, ast.alias) else (
            node.module or "", node.level)
        label = "." * level + dotted
        first, *rest = dotted.split(".")
        if level:
            if level - 1 > len(folders):
                return Target(None, label, internal=True)
            return self._inside(_join(*folders[:len(folders) - level + 1], first, *rest), label)
        if first in sys.builtin_module_names:
            return Target(None, label)
        candidates = self._candidates(path, node, first, rest)
        if not candidates:
            return Target(None, label)
        stdlib = first in sys.stdlib_module_names
        nearest = candidates[0]
        only = len(candidates) == 1 or (not folders and self._is_root_module(nearest))
        if only and self._is_certain(nearest, folders):
            may_be_library = (stdlib or path.endswith(f"/{first}.py")
                              or (rest and nearest not in self._packages)
                              or self._wraps_library(nearest, first))
            if not folders or not may_be_library:
                return self._inside(_join(nearest, *rest), label)
        fitting = [c for c in candidates if self._has_asked(path, node, c, rest)]
        # `tienda/tienda.py` no hace dudar de `tienda` si el paquete ya tiene lo que se pide.
        fitting = [c for c in fitting if not any(
            c != outer and (not outer or c.startswith(f"{outer}/")) for outer in fitting)]
        if len(fitting) == 1 and not self._wraps_library(fitting[0], first) and (
                not stdlib or self._is_root_module(fitting[0])):
            return Target(_join(fitting[0], *rest), label)
        return Target(None, label, ambiguous=True)

    def _inside(self, module: str, label: str) -> Target:
        known = not module or module in self._modules
        return Target(module if known else None, label, internal=not known)

    def _candidates(self, path: str, node: ast.alias | ast.ImportFrom, first: str,
                    rest: list[str]) -> list[str]:
        """Los módulos del proyecto que pueden ser `first`, se ejecute desde donde se ejecute: los
        que están en la carpeta del código, en las de más arriba o en el `src` más cercano."""
        folders = path.split("/")[:-1]
        above = ["/".join(folders[:depth]) for depth in range(len(folders), -1, -1)]
        stdlib = first in sys.stdlib_module_names

        def places(can_be) -> list[str]:
            def has_it(base: str) -> bool:
                module = _join(base, first)
                # Un módulo que importa su propio nombre busca la biblioteca, no a sí mismo.
                return path != f"{module}.py" and can_be(module)

            sources = [base for base in self._source_folders if has_it(base)]
            shared = {base: len(os.path.commonprefix([base.split("/")[:-1], folders]))
                      for base in sources}
            nearest = [base for base in sources if shared[base] == max(shared.values())]
            found = [base for base in above if has_it(base)]
            return [_join(base, first) for base in dict.fromkeys(found + nearest)]

        def is_module(module: str) -> bool:
            if stdlib and self._in_package(module.rpartition("/")[0]):
                return False
            return bool(self._modules.get(module))

        def is_folder(module: str) -> bool:
            full = _join(module, *rest)
            return full in self._modules and (
                bool(self._modules[full]) or not (asked := self._asked(path, node))
                or any(_join(full, name) in self._modules for name in asked))

        modules = places(is_module)
        if first == self.root_name and "" in self._packages:  # la carpeta es el propio paquete
            modules.append("")
        # Un módulo o paquete normal gana a una carpeta sin __init__.py esté donde esté.
        if stdlib or any(_join(module, *rest) in self._modules for module in modules):
            return modules
        return modules + places(is_folder)

    def _is_root_module(self, module: str) -> bool:
        """Si es lo que Python encuentra al ejecutar desde la raíz del proyecto."""
        return not module or ("/" not in module and "" not in self._packages)

    def _is_certain(self, module: str, folders: list[str]) -> bool:
        """Si el código de `folders` lo encuentra se ejecute como se ejecute: lo de la raíz y los
        paquetes de su `src`. Entre lo que hay dentro de `src` no es seguro, porque desde la raíz
        se importa como `src.modulo`."""
        if self._is_root_module(module):
            return True
        own = module.split("/")
        source, service = own[:-1], own[:-2]
        return (source[-1:] == ["src"] and module in self._packages
                and not self._in_package("/".join(source)) and folders[:len(service)] == service
                and (folders[:len(own)] == own or folders[:len(source)] != source))

    def _wraps_library(self, module: str, name: str) -> bool:
        """Si el módulo importa su propio nombre: hay una biblioteca que se llama igual."""
        if module not in self._wrappers:
            file = self._modules.get(module)
            self._wrappers[module] = bool(file) and any(
                self._imports_its_name(module, name, node) for node in self._import_nodes(file))
        return self._wrappers[module]

    def _imports_its_name(self, module: str, name: str, node: ast.Import | ast.ImportFrom) -> bool:
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        else:
            targets = [] if node.level else [f"{node.module}.{a.name}" for a in node.names]
        for first, *rest in (target.split(".") for target in targets):
            if first == name and (not rest or _join(module, rest[0]) not in self._modules):
                return True
        return False

    def _asked(self, path: str, node: ast.alias | ast.ImportFrom) -> set[str]:
        """Lo que se pide del módulo: los nombres de `from x import a, b`, los atributos que se
        usan de `import x` o, con `import *`, los nombres que usa el archivo."""
        if isinstance(node, ast.ImportFrom) and node.names[0].name != "*":
            return {alias.name for alias in node.names}
        if path not in self._used:
            self._used[path] = _used_names(self._tree(path))
        origin = "" if isinstance(node, ast.ImportFrom) else node.asname or node.name
        return self._used[path].get(origin, set())

    def _has_asked(self, path: str, node: ast.alias | ast.ImportFrom, module: str,
                   rest: list[str]) -> bool:
        """Si se ve que `module.rest` existe y tiene lo que se pide de él."""
        full = _join(module, *rest)
        if full not in self._modules:
            return False
        asked = self._asked(path, node)
        if isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            return any(self._has_name(full, name) for name in asked)
        if not asked and not rest and module and self._in_package(module.rpartition("/")[0]):
            return False  # `import x` sin usarlo: en un paquete lo normal es que sea la biblioteca
        return all(self._has_name(full, name) for name in asked)

    def _has_name(self, module: str, name: str) -> bool:
        """Si se ve que el módulo tiene ese nombre, sin seguir los `import` que dependen de cómo
        se ejecute. De un archivo que no se lee no se puede decir que no lo tenga."""
        pending, seen = [module], set()
        while pending:
            module = pending.pop()
            if _join(module, name) in self._modules:
                return True
            file = self._modules.get(module)
            if file is None or file in seen:
                continue
            seen.add(file)
            if self.sources[file] is None or name in self._bound_names(file):
                return True
            for node in self._import_nodes(file):
                if isinstance(node, ast.ImportFrom) and node.level and node.names[0].name == "*":
                    source = self._resolve(file, node).module
                    if source and self._modules.get(source) and self._exports(
                            self._modules[source], name):
                        pending.append(source)
        return False

    def _bound_names(self, path: str) -> set[str]:
        if path not in self._bound:
            tree = self._tree(path)
            self._bound[path] = _module_names(tree) if tree else {
                match[1] or match[2] for match in _LINE_DEFINITION.finditer(self.sources[path])}
        return self._bound[path]

    def _in_package(self, folder: str) -> bool:
        parts = folder.split("/")
        return any("/".join(parts[:depth]) in self._packages for depth in range(1, len(parts) + 1))

    def _add_missing(self, found: Imports, target: Target) -> None:
        if target.ambiguous:
            found.ambiguous.append(target.label)
        elif target.internal:
            found.unresolved.append(target.label)
        else:
            found.external.append(target.label.split(".")[0])

    def _add_file(self, found: Imports, path: str, module: str) -> None:
        target = self._modules.get(module)
        if not target or target == path:
            return
        if self.sources[target] is None:
            found.unread.append(target)
        else:
            found.files.append(target)

    # --- qué es cada nombre ---

    def _lookup(self, module: str, name: str) -> Symbol:
        """Qué es `módulo.name`, siguiendo las reexportaciones."""
        seen = set()
        while True:
            submodule = _join(module, name)
            fallback = (Symbol("module", module=submodule)
                        if submodule in self._modules else None)
            if (module, name) in seen:
                return fallback or UNKNOWN
            seen.add((module, name))
            path = self._modules.get(module)
            symbol = self._find(path, name) if path else None
            if symbol is None or symbol == HIDDEN:
                every_module_has_it = name.startswith("__") and name.endswith("__")
                return fallback or symbol or (UNKNOWN if every_module_has_it else MISSING)
            if symbol.kind != "import":
                return symbol
            module, name = symbol.module, symbol.name

    def _find(self, path: str, name: str) -> Symbol | None:
        """Lo que liga `name` en el archivo, contando sus `import *`; None si nada puede."""
        if (path, name) not in self._found:
            self._found[path, name] = self._search(path, name)
        return self._found[path, name]

    def _search(self, path: str, name: str) -> Symbol | None:
        """Reúne lo que puede ser el nombre, de lo último que lo liga hacia atrás, hasta algo
        que se ejecute seguro."""
        pending: list[tuple[str | Symbol, bool]] = [(path, True)]  # lo último se mira primero
        visited, candidates = set(), []
        while pending:
            item, sure = pending.pop()
            if isinstance(item, Symbol):
                candidates.append(item)
                if sure:
                    break
                continue
            if item in visited:
                continue
            visited.add(item)
            table = self._table(item)
            if table is None or table.opaque:
                pending.append((HIDDEN, False))
            if table is None:
                continue
            own = [table.names[name]] if name in table.names else []
            for binding in sorted(table.stars + own, key=lambda b: b.position):
                source, certain = binding.source, sure and binding.sure
                if isinstance(source, Symbol):
                    pending.append((source, certain))
                    continue
                public = None if source is None else self._exports(source, name)
                if public is None:
                    pending.append((HIDDEN, False))
                elif public:
                    pending += self._star_submodule(source, name, certain)
                    pending.append((source, certain))
        if not candidates:
            return None
        return candidates[0] if all(c == candidates[0] for c in candidates) else UNKNOWN

    def _star_submodule(self, path: str, name: str, sure: bool) -> list[tuple[Symbol, bool]]:
        """El submódulo que `import *` de un paquete puede traer aunque este no lo nombre: lo
        trae seguro si está en `__all__`; si no, solo si ya estaba cargado."""
        folders = path.split("/")
        submodule = "/".join([*folders[:-1], name])
        if folders[-1] != "__init__.py" or submodule not in self._modules:
            return []
        if name in (self._public[path] or ()):
            return [(Symbol("module", module=submodule), sure)]
        return [(HIDDEN, False)]

    def _star_submodules(self, module: str) -> list[str]:
        """Los submódulos que `import *` carga porque están en `__all__`."""
        file = self._modules.get(module)
        public = self._public_of(file) if file else None
        found = [self._lookup(module, name) for name in sorted((public or set()) - {""})]
        return [s.module for s in found if s.kind == "module"
                and s.module.rpartition("/")[0] == module]

    def _public_of(self, path: str) -> set[str] | None:
        if path not in self._public:
            self._public[path] = _public_names(self._tree(path))
        return self._public[path]

    def _exports(self, path: str, name: str) -> bool | None:
        """Si `from archivo import *` trae ese nombre; None si no se puede saber."""
        public = self._public_of(path)
        if public is None:
            return None
        if public:
            return name in public - {""}
        return not name.startswith("_")

    def _follow(self, symbol: Symbol | None, rest: list[str]) -> Symbol:
        if symbol is None:
            return MISSING
        if symbol.kind == "import":
            symbol = self._lookup(symbol.module, symbol.name)
        while symbol.kind == "module" and rest:
            symbol = self._lookup(symbol.module, rest.pop(0))
        return symbol

    def _table(self, path: str) -> Names | None:
        if path not in self._tables:
            tree, text = self._tree(path), self.sources.get(path)
            if tree:
                table = self._collect(path, tree.body)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Global):
                        for name in node.names:
                            table.bind(name, UNKNOWN)
                    elif (isinstance(node, ast.Name) and node.id in ("globals", "exec")) or (
                            isinstance(node, ast.Attribute) and node.attr == "modules"):
                        table.opaque = True
                table.opaque |= "__getattr__" in table.names
            elif text is not None:  # con errores: solo lo que se ve línea a línea
                table = self._collect(path, self._import_nodes(path))
                for match in _LINE_DEFINITION.finditer(text):
                    table.bind(match[1] or match[2], UNKNOWN)
                table.opaque = True
            else:
                table = None
            self._tables[path] = table
        return self._tables[path]

    def _collect(self, path: str, statements: list) -> Names:
        """Los nombres que ligan esas sentencias, sin entrar en funciones ni clases."""
        table, overloaded = Names(), set()
        pending = [(node, False) for node in reversed(statements)]  # sin recursión
        while pending:
            node, conditional = pending.pop()
            table.position += 1
            if isinstance(node, _DEFINITIONS):
                table.bind(node.name, Symbol("definition", path, name=node.name, node=node),
                           conditional)
                if _has_decorator(node, "overload"):
                    overloaded.add(node.name)
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name, symbol = self._imported_module(path, alias)
                    table.bind(name, symbol, conditional)
                continue
            if isinstance(node, ast.ImportFrom):
                target = self._resolve(path, node)
                for alias in node.names:
                    if alias.name == "*":
                        source = (None if target.module is None
                                  else self._modules.get(target.module))
                        table.star(source, conditional)
                    else:
                        symbol = (UNKNOWN if target.module is None else
                                  Symbol("import", module=target.module, name=alias.name))
                        table.bind(alias.asname or alias.name, symbol, conditional)
                continue
            assigns = isinstance(node, ast.Assign) or (
                isinstance(node, ast.AnnAssign) and node.value)
            assigned = set(_assigned_names(node)) if assigns else set()
            for name in _bound_names(node):
                previous = table.names.get(name)
                optional = conditional and previous and previous.source.kind == "import"
                if (optional and name in assigned and isinstance(node.value, ast.Constant)
                        and node.value.value is None):
                    continue  # la alternativa `f = None` de un import opcional
                symbol = (Symbol("definition", path, name=name, node=node)
                          if name in assigned else UNKNOWN)
                table.bind(name, symbol, conditional)
            # `with` se ejecuta siempre; el resto de bloques, según.
            nested = conditional or not isinstance(node, (ast.With, ast.AsyncWith))
            children = [child for child in ast.iter_child_nodes(node) if isinstance(child, _BLOCKS)]
            pending += [(child, nested) for child in reversed(children)]
        for name in overloaded:  # no se sabe qué variante se usa
            table.bind(name, UNKNOWN)
        return table

    def _imported_module(self, path: str, alias: ast.alias) -> tuple[str, Symbol]:
        """El nombre que deja `import a.b.c [as d]` y lo que significa."""
        first = alias.asname or alias.name.split(".")[0]
        module = self._resolve(path, alias).module
        if module is None:
            return first, UNKNOWN
        if not alias.asname:  # `import a.b.c` deja disponible `a`
            parts = module.split("/")
            module = "/".join(parts[:len(parts) - alias.name.count(".")])
        return first, Symbol("module", module=module)

    # --- lo que usa el código ---

    def _references(self, path: str, lines: list[tuple[int, int]] | None
                    ) -> tuple[list[tuple[str, Symbol | None]], set[str]]:
        """Los nombres (`a`, `a.b.c`) que usa el código y que pueden venir de un `import`, cada
        uno con el import local que lo liga (None: el del módulo), y todos los atributos, que
        dicen qué métodos se usan aunque el objeto no sea un nombre importado (`c.total`)."""
        def inside(number: int) -> bool:
            return lines is None or any(start <= number <= end for start, end in lines)

        tree = self._tree(path)
        if not tree:
            text = (self.sources.get(path) or "").split("\n")
            names = dict.fromkeys(
                name for number, line in enumerate(text, start=1) if inside(number)
                and not line.lstrip().startswith(("import ", "from "))
                for name in _DOTTED_NAME.findall(line))
            return ([(name, None) for name in names],
                    {part for name in names for part in name.split(".")[1:]})
        uses, attributes = [], set()
        pending: list[tuple[ast.AST, tuple]] = [(tree, ())]  # nodo y bloques que lo rodean
        while pending:
            node, scopes = pending.pop()
            if isinstance(node, ast.Attribute) and inside(node.lineno):
                attributes.add(node.attr)
            if isinstance(node, (ast.Name, ast.Attribute)) and (dotted := _dotted(node)):
                attributes.update(dotted.split(".")[1:] if inside(node.lineno) else ())
                if isinstance(node.ctx, ast.Load) and inside(node.lineno):
                    shadowed, local = _local_meaning(scopes, dotted.split(".")[0])
                    if not shadowed:
                        uses.append((node.lineno, node.col_offset, dotted, local))
                continue
            pending += self._children(path, node, scopes)
        uses.sort(key=lambda use: use[:2])
        return list(dict.fromkeys((dotted, local) for *_, dotted, local in uses)), attributes

    def _children(self, path: str, node: ast.AST, scopes: tuple) -> list[tuple[ast.AST, tuple]]:
        """Los hijos de un nodo, cada uno con los bloques que definen sus nombres locales."""
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            local = self._collect(path, node.body) if isinstance(node.body, list) else Names()
            arguments = [a for a in ast.walk(node.args) if isinstance(a, ast.arg)]
            for argument in arguments:
                local.bind(argument.arg, UNKNOWN)
            for child in ast.walk(node):
                if isinstance(child, ast.Nonlocal):  # una función de dentro puede reasignarlo
                    for name in child.names:
                        if name in local.names:
                            local.bind(name, UNKNOWN)
            for name in _declared_outside(body):
                local.names.pop(name, None)
            outside = [*node.args.defaults, *filter(None, node.args.kw_defaults),
                       *getattr(node, "decorator_list", [])]
            for annotation in [a.annotation for a in arguments] + [getattr(node, "returns", None)]:
                outside += _annotation(annotation)
            return ([(child, scopes) for child in outside]
                    + [(child, (*scopes, ("function", local))) for child in body])
        if isinstance(node, ast.ClassDef):
            inner = (*scopes, ("class", self._collect(path, node.body)))
            outside = [*node.bases, *node.keywords, *node.decorator_list]
            return [(c, scopes) for c in outside] + [(c, inner) for c in node.body]
        if isinstance(node, _COMPREHENSIONS):
            local = Names()
            for generator in node.generators:
                for name in _assigned_names(generator):
                    local.bind(name, UNKNOWN)
            scopes = (*scopes, ("function", local))
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, ast.AnnAssign):
            children = [c for c in children if c is not node.annotation]
            children += _annotation(node.annotation)
        return [(child, scopes) for child in children]

    def _describe(self, found: dict, symbol: Symbol, attributes: set[str]) -> None:
        pending = [(symbol, attributes)]
        while pending:
            symbol, wanted = pending.pop()
            path, node = symbol.path, symbol.node
            key = path, node  # `A, B = ...` es una sola sentencia
            if key in found:
                continue
            if path not in self._lines:
                self._lines[path] = self.sources[path].replace("\r\n", "\n").split("\n")
            text = self._lines[path]
            start = _first_line(node)
            body = "\n".join(text[start - 1:node.end_lineno]).rstrip()
            found[key] = Definition(path, symbol.name, start, node.end_lineno, body, node,
                                    attributes)
            if not isinstance(node, ast.ClassDef):
                continue
            # Los métodos que se usan y no están en la clase se buscan en sus bases.
            missing = wanted - {n for child in node.body for n in _member_names(child)}
            for base in filter(None, map(_dotted, node.bases)):
                first, *rest = base.split(".")
                parent = self._follow(self._find(path, first), rest)
                if parent.kind == "definition" and isinstance(parent.node, ast.ClassDef):
                    own = {n for child in parent.node.body for n in _member_names(child)}
                    if missing & own:
                        pending.append((parent, missing))
                    elif missing:  # quizá lo tenga una base suya
                        self._search_ancestors(found, parent, missing, attributes)

    def _search_ancestors(self, found: dict, symbol: Symbol, missing: set[str],
                          attributes: set[str]) -> None:
        pending, seen = [symbol], set()
        while pending:
            symbol = pending.pop()
            if (symbol.path, symbol.name) in seen:
                continue
            seen.add((symbol.path, symbol.name))
            for base in filter(None, map(_dotted, symbol.node.bases)):
                first, *rest = base.split(".")
                parent = self._follow(self._find(symbol.path, first), rest)
                if parent.kind == "definition" and isinstance(parent.node, ast.ClassDef):
                    if missing & {n for c in parent.node.body for n in _member_names(c)}:
                        self._describe(found, parent, attributes)
                    else:
                        pending.append(parent)

    # --- el texto ---

    def _tree(self, path: str) -> ast.Module | None:
        if path not in self._trees:
            text = self.sources.get(path)
            self._trees[path] = None if text is None else _parse(text)
            if text is not None and self._trees[path] is None:
                self.broken.add(path)
        return self._trees[path]

    def _import_nodes(self, path: str) -> list[ast.Import | ast.ImportFrom]:
        if path not in self._imports:
            tree = self._tree(path)
            if tree:  # también los de dentro de funciones, `try` y `TYPE_CHECKING`
                nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
            else:
                lines = [line.strip() for line in (self.sources.get(path) or "").splitlines()]
                trees = [_parse(line) for line in lines if line.startswith(("import ", "from "))]
                nodes = [node for tree in trees if tree for node in tree.body]
            self._imports[path] = nodes
        return self._imports[path]


def _join(*parts: str) -> str:
    return "/".join(filter(None, parts))


def _parse(text: str) -> ast.Module | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos sobre el código ajeno
        try:
            return ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None


def _local_meaning(scopes: tuple, name: str) -> tuple[bool, Symbol | None]:
    """(tapado, import local): si un nombre local impide que sea el del módulo, o lo liga."""
    for index in range(len(scopes) - 1, -1, -1):
        kind, table = scopes[index]
        if kind == "class" and index != len(scopes) - 1:
            continue  # lo de una clase no se ve desde sus métodos
        if name in table.names:
            _, symbol, sure = table.names[name]
            if kind == "class" and not sure:
                return True, None  # según se ejecute, es el de la clase o el del módulo
            imported = symbol.kind in ("import", "module")
            return not imported, symbol if imported else None
    return False, None


def _declared_outside(body: list) -> set[str]:
    """Los `global` y `nonlocal` de una función, sin los de las funciones y clases de dentro."""
    names, pending = set(), list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif not isinstance(node, (*_DEFINITIONS, ast.expr)):
            pending += ast.iter_child_nodes(node)
    return names


def _walk_expressions(node: ast.AST):
    """Los nodos de una sentencia sin sus bloques ni las variables de las comprensiones."""
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        skipped = current.target if isinstance(current, ast.comprehension) else None
        pending += [c for c in ast.iter_child_nodes(current)
                    if c is not skipped and not isinstance(c, (*_BLOCKS, ast.Lambda))]


def _bound_names(node: ast.AST) -> list[str]:
    """Todos los nombres que liga la sentencia: asignación, `for`, `with`, `:=`, `match`…"""
    names = []
    for child in _walk_expressions(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            names.append(child.id)
        elif isinstance(child, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and child.name:
            names.append(child.name)
        elif isinstance(child, ast.MatchMapping) and child.rest:
            names.append(child.rest)
    if isinstance(node, ast.match_case):
        names += [n for p in ast.walk(node.pattern)
                  for n in (getattr(p, "name", None), getattr(p, "rest", None)) if n]
    return names


def _module_names(tree: ast.Module) -> set[str]:
    """Los nombres que se ve que liga un módulo, sin seguir sus `import`."""
    names = {name for node in ast.walk(tree) if isinstance(node, ast.Global)
             for name in node.names}
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, _DEFINITIONS):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        else:
            names.update(_bound_names(node))
            pending += [c for c in ast.iter_child_nodes(node) if isinstance(c, _BLOCKS)]
    return names


def _used_names(tree: ast.Module | None) -> dict[str, set[str]]:
    """Los nombres que se leen y, de cada uno, sus atributos: `a.b.c` -> {"": {"a"}, "a": {"b"},
    "a.b": {"c"}}."""
    used: dict[str, set[str]] = {}
    for node in ast.walk(tree) if tree else ():
        if not isinstance(getattr(node, "ctx", None), ast.Load):
            continue
        if isinstance(node, ast.Name):
            used.setdefault("", set()).add(node.id)
        elif isinstance(node, ast.Attribute) and (base := _dotted(node.value)):
            used.setdefault(base, set()).add(node.attr)
    return used


def _assigned_names(node: ast.AST) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else (
        [node.target] if hasattr(node, "target") else [])
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _member_names(node: ast.stmt) -> list[str]:
    return [node.name] if isinstance(node, _DEFINITIONS) else (
        _assigned_names(node) if isinstance(node, (ast.Assign, ast.AnnAssign)) else [])


def _public_names(tree: ast.Module | None) -> set[str] | None:
    """Lo que dice `__all__`: vacío si no lo hay, None si no se puede saber."""
    public: set[str] = set()
    for node in ast.walk(tree) if tree else ():
        if isinstance(node, ast.Attribute) and _dotted(node.value) == "__all__":
            return None  # `__all__.append(...)`
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value:
            if "__all__" not in _assigned_names(node):
                continue
            try:
                public |= set(ast.literal_eval(node.value)) | {""}  # "": hay `__all__`
            except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
                return None
    return public


def _dotted(node: ast.expr) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def _annotation(node: ast.expr | None) -> list[ast.expr]:
    """La anotación, y lo que digan las que van entre comillas."""
    if node is None:
        return []
    nodes = [node]
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            tree = _parse(child.value)
            if tree and len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                for inner in ast.walk(tree.body[0].value):
                    ast.copy_location(inner, child)
                nodes.append(tree.body[0].value)
    return nodes


def _has_decorator(node: ast.stmt, *names: str) -> bool:
    return any((_dotted(d) or "").split(".")[-1] in names
               for d in getattr(node, "decorator_list", []))


def _first_line(node: ast.stmt) -> int:
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def _class_members(node: ast.ClassDef, used: set[str], is_shown) -> tuple[list, list[str]]:
    """Las firmas que se enseñan de una clase (atributos, `__init__` y métodos que se usan) y
    los nombres del resto."""
    variants: dict[str, list] = {}  # una redefinición sustituye, salvo sobrecargas y propiedades
    attributes, others = [], []
    for child in node.body:
        if isinstance(child, _FUNCTIONS):
            keep = _has_decorator(child, "overload", "setter", "deleter") or any(
                _has_decorator(c, "overload") for c in variants.get(child.name, []))
            variants[child.name] = [*variants.get(child.name, []), child] if keep else [child]
        elif isinstance(child, ast.ClassDef):
            others.append(child.name)
        elif isinstance(child, (ast.Assign, ast.AnnAssign)) and not is_shown(child):
            if len(attributes) == MAX_CLASS_ATTRIBUTES:
                others += _assigned_names(child)
                continue
            if child.value and len(ast.unparse(child.value)) > MAX_VALUE_CHARS:
                child = copy.copy(child)
                child.value = ast.Constant(...)
            attributes.append(child)
    methods = []
    for name, nodes in variants.items():
        if name == "__init__" or name in used:
            methods += [_without_body(n) for n in nodes if not is_shown(n)]
        elif not name.startswith("_"):
            others.append(name)
    return [*attributes, *methods], others


def _without_body(node: ast.stmt, members: list[ast.stmt] = ()) -> ast.stmt:
    """La definición con su descripción y esos miembros en lugar del cuerpo."""
    description = (ast.get_docstring(node) or "").split("\n\n")[0][:200]
    body = ([ast.Expr(ast.Constant(description))] if description else []) + list(members)
    stub = copy.copy(node)
    stub.body = body or [ast.Expr(ast.Constant(...))]
    return stub


def _walk_levels(start: str, neighbours, depth: int | None) -> list[tuple[str, int]]:
    seen, frontier, found, level = {start}, [start], [], 0
    while frontier and (depth is None or level < depth):
        level += 1
        frontier = sorted({n for path in frontier for n in neighbours(path)} - seen)
        seen.update(frontier)
        found += [(path, level) for path in frontier]
    return found
