"""De qué depende cada archivo Python de un proyecto, según sus `import`.

Trabaja sobre los textos que le dan: no abre archivos y nunca importa ni ejecuta código.
"""
import ast
import copy
import re
import sys
import warnings
from dataclasses import dataclass, field

MAX_SIGNATURE_CHARS = 800
_DOTTED_NAME = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*")
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass
class Imports:
    """Lo que importa un archivo."""
    files: list[str] = field(default_factory=list)       # del proyecto
    external: list[str] = field(default_factory=list)    # biblioteca estándar y paquetes instalados
    unresolved: list[str] = field(default_factory=list)  # deberían estar en el proyecto y no están
    unread: list[str] = field(default_factory=list)      # están, pero no se pueden leer


@dataclass
class Definition:
    path: str
    name: str
    start_line: int
    end_line: int
    signature: str
    body: str


class DependencyGraph:
    """`sources`: ruta relativa (con `/`) de cada archivo Python -> texto, o None si no se lee."""

    def __init__(self, sources: dict[str, str | None], root_name: str = ""):
        self.sources = sources
        self.root_name = root_name
        self.broken: set[str] = set()  # archivos con errores de sintaxis que se han mirado
        self._trees: dict[str, ast.Module | None] = {}
        # Módulo ("tienda/precios") -> archivo; None en los paquetes sin __init__.py.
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

    def imports(self, path: str) -> Imports:
        """Las dependencias directas de un archivo."""
        found = Imports()
        for node in self._imports_of(path):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._add(found, path, *self._resolve(path, alias.name, 0))
                continue
            module, label = self._resolve(path, node.module or "", node.level)
            if module is None:
                self._add(found, path, module, label)
                continue
            for alias in node.names:
                submodule = _join(module, alias.name)
                if submodule in self._modules:
                    self._add(found, path, submodule, label)
                    continue
                self._add(found, path, module, label)
                if alias.name != "*" and self._lookup(module, alias.name)[0] == "missing":
                    where = self._modules.get(module) or module or "la raíz"
                    found.unresolved.append(f"{alias.name} (no está definido en {where})")
        for values in (found.files, found.external, found.unresolved, found.unread):
            values[:] = dict.fromkeys(values)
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
        bindings, stars = self._bindings(path)
        found: dict[tuple[str, str], Definition] = {}
        for reference in references:
            first, *rest = reference.split(".")
            target = None
            if first in bindings:
                target = bindings[first]
            else:
                for module in stars:
                    if self._exported(module, first):
                        target, rest = ("module", module), [first, *rest]
                        break
            while target and target[0] == "module" and rest:
                target = self._lookup(target[1], rest.pop(0))
            if target and target[0] == "definition" and target[1] != path:
                self._describe(found, target[1], target[2], attributes)
        return list(found.values())

    def _describe(self, found: dict, path: str, node: ast.stmt, attributes: set[str]) -> None:
        name = _defined_names(node)[0]
        if (path, name) in found:
            return
        lines = self.sources[path].replace("\r\n", "\n").split("\n")
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        body = "\n".join(lines[start - 1:node.end_lineno]).rstrip()
        try:
            signature = _signature(node, attributes)
        except RecursionError:
            return
        if len(signature) > MAX_SIGNATURE_CHARS:
            signature = signature[:MAX_SIGNATURE_CHARS] + " …"
        found[path, name] = Definition(path, name, start, node.end_lineno, signature, body)
        if isinstance(node, ast.ClassDef):  # los métodos heredados que se usan
            missing = attributes - {n for child in node.body for n in _defined_names(child)}
            bindings, _ = self._bindings(path)
            module = self._module_of(path)
            for base in filter(None, map(_dotted, node.bases)):
                first, *rest = base.split(".")
                target = bindings.get(first) or self._lookup(module, first)
                while target[0] == "module" and rest:
                    target = self._lookup(target[1], rest.pop(0))
                if (target[0] == "definition" and isinstance(target[2], ast.ClassDef)
                        and missing & {n for c in target[2].body for n in _defined_names(c)}):
                    self._describe(found, target[1], target[2], attributes)

    def _tree(self, path: str) -> ast.Module | None:
        if path not in self._trees:
            text = self.sources.get(path)
            self._trees[path] = None if text is None else _parse(text)
            if text is not None and self._trees[path] is None:
                self.broken.add(path)
        return self._trees[path]

    def _imports_of(self, path: str) -> list[ast.Import | ast.ImportFrom]:
        tree = self._tree(path)
        if tree:  # también los de dentro de funciones, `try` y `TYPE_CHECKING`
            return [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        nodes = []
        for line in (self.sources.get(path) or "").splitlines():
            if line.lstrip().startswith(("import ", "from ")):
                line_tree = _parse(line.strip())
                nodes += line_tree.body if line_tree else []
        return nodes

    def _references(self, path: str, lines: list[tuple[int, int]] | None
                    ) -> tuple[list[str], set[str]]:
        """Los nombres (`a`, `a.b.c`) que usa el código, y todos los atributos, que dicen qué
        métodos se usan aunque el objeto no sea un nombre importado (`c.total`)."""
        def inside(number: int) -> bool:
            return lines is None or any(start <= number <= end for start, end in lines)

        tree = self._tree(path)
        if not tree:
            text = (self.sources.get(path) or "").split("\n")
            names = list(dict.fromkeys(
                name for number, line in enumerate(text, start=1) if inside(number)
                and not line.lstrip().startswith(("import ", "from "))
                for name in _DOTTED_NAME.findall(line)))
            return names, {part for name in names for part in name.split(".")[1:]}
        uses = sorted(
            (node.lineno, node.col_offset, name)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Name, ast.Attribute)) and inside(node.lineno)
            and (name := _dotted(node)))
        attributes = {n.attr for n in ast.walk(tree)
                      if isinstance(n, ast.Attribute) and inside(n.lineno)}
        return list(dict.fromkeys(name for *_, name in uses)), attributes

    def _bindings(self, path: str) -> tuple[dict[str, tuple], list[str]]:
        """Qué significa cada nombre importado, y los módulos importados con `*`."""
        bindings: dict[str, tuple] = {}
        stars: list[str] = []
        for node in self._imports_of(path):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module, _ = self._resolve(path, alias.name, 0)
                    if module is None:
                        continue
                    if alias.asname:
                        bindings[alias.asname] = ("module", module)
                    else:  # `import a.b.c` deja disponible `a`
                        parts = module.split("/")
                        top = "/".join(parts[:len(parts) - alias.name.count(".")])
                        bindings[alias.name.split(".")[0]] = ("module", top)
                continue
            module, _ = self._resolve(path, node.module or "", node.level)
            if module is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    stars.append(module)
                else:
                    bindings[alias.asname or alias.name] = self._lookup(module, alias.name)
        return bindings, stars

    def _resolve(self, path: str, dotted: str, level: int) -> tuple[str | None, str]:
        """El módulo del proyecto al que se refiere un `import`; si no, (None, por qué)."""
        parts = dotted.split(".") if dotted else []
        label = "." * level + dotted
        folders = path.split("/")[:-1]
        if level:
            if level - 1 > len(folders):
                return None, f"?{label}"
            module = "/".join(folders[:len(folders) - level + 1] + parts)
            return (module, label) if not module or module in self._modules else (None, f"?{label}")
        if parts[0] in sys.builtin_module_names:
            return None, label
        # Como Python: la carpeta del archivo y las de encima, salvo que sean paquetes, y `src`.
        own = ["/".join(folders[:depth]) for depth in range(len(folders), 0, -1)]
        bases = [b for b in own if b not in self._packages]
        if not (parts[0] in sys.stdlib_module_names and "" in self._packages):
            bases.append("")
        bases += [b for b in self._source_folders if b not in self._packages]
        partial = False
        for base in bases:
            if _join(base, parts[0]) in self._modules:
                module = _join(base, "/".join(parts))
                if module in self._modules:
                    return module, label
                partial = True
        if parts[0] == self.root_name and "" in self._packages:  # la carpeta es el propio paquete
            module = "/".join(parts[1:])
            if not module or module in self._modules:
                return module, label
            partial = True
        return None, f"?{label}" if partial else label

    def _add(self, found: Imports, path: str, module: str | None, label: str) -> None:
        if module is None:  # "?" marca lo que no se ha podido resolver
            if label.startswith("?"):
                found.unresolved.append(label[1:])
            else:
                found.external.append(label.split(".")[0])
            return
        target = self._modules.get(module)
        if not target or target == path:
            return
        if self.sources[target] is None:
            found.unread.append(target)
        else:
            found.files.append(target)

    def _module_of(self, path: str) -> str:
        return path[:-len(".py")].removesuffix("__init__").rstrip("/")

    def _lookup(self, module: str, name: str, seen: frozenset = frozenset()) -> tuple:
        """Qué es `módulo.name`: ("definition", archivo, nodo), ("module", módulo),
        ("missing",) o ("unknown",) si no se puede saber."""
        submodule = _join(module, name)
        fallback = ("module", submodule) if submodule in self._modules else ("missing",)
        path = self._modules.get(module)
        if not path or (module, name) in seen:
            return fallback
        tree = self._tree(path)
        if not tree:
            return fallback if fallback[0] == "module" else ("unknown",)
        seen = seen | {(module, name)}
        statements = list(_top_level(tree.body))
        defining = [s for s in statements if name in _defined_names(s)]
        for node in defining:
            if isinstance(node, _DEFINITIONS):
                return "definition", path, node
        stars = []
        for node in statements:
            if not isinstance(node, ast.ImportFrom):
                continue
            source, _ = self._resolve(path, node.module or "", node.level)
            for alias in node.names:
                if alias.name == "*" and source is not None:
                    stars.append(source)
                elif (alias.asname or alias.name) == name:
                    if source is None:
                        return ("unknown",)  # reexporta algo externo
                    return self._lookup(source, alias.name, seen)
        if defining:
            return "definition", path, defining[0]
        for source in stars:
            result = self._lookup(source, name, seen)
            if result[0] != "missing":
                return result
        imported = any((a.asname or a.name.split(".")[0]) == name
                       for s in statements if isinstance(s, ast.Import) for a in s.names)
        if fallback[0] == "missing" and (imported or "__getattr__" in
                                         {n for s in statements for n in _defined_names(s)}):
            return ("unknown",)
        return fallback

    def _exported(self, module: str, name: str) -> bool:
        """Si `from módulo import *` trae ese nombre."""
        path = self._modules.get(module)
        tree = self._tree(path) if path else None
        if not tree:
            return False
        for node in _top_level(tree.body):
            if "__all__" in _defined_names(node):
                try:
                    return name in ast.literal_eval(node.value)
                except (ValueError, TypeError, AttributeError):
                    break  # __all__ calculado
        return not name.startswith("_") and self._lookup(module, name)[0] == "definition"


def _join(module: str, name: str) -> str:
    return f"{module}/{name}" if module else name


def _parse(text: str) -> ast.Module | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avisos sobre el código ajeno
        try:
            return ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            return None


def _top_level(statements: list):
    """Las sentencias del módulo, también las que están dentro de `if`, `try` o `with`."""
    for node in statements:
        yield node
        if isinstance(node, _DEFINITIONS):
            continue
        for attribute in ("body", "orelse", "finalbody"):
            yield from _top_level(getattr(node, attribute, []))
        for handler in getattr(node, "handlers", []):
            yield from _top_level(handler.body)


def _defined_names(node: ast.stmt) -> list[str]:
    if isinstance(node, _DEFINITIONS):
        return [node.name]
    targets = node.targets if isinstance(node, ast.Assign) else (
        [node.target] if isinstance(node, ast.AnnAssign) else [])
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _dotted(node: ast.expr) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def _signature(node: ast.stmt, attributes: set[str]) -> str:
    """La declaración y la primera parte de su descripción, sin el cuerpo. De una clase, las
    firmas de `__init__` y de los métodos que se usan, y los nombres de los demás."""
    if not isinstance(node, _DEFINITIONS):
        return ast.unparse(node)
    if not isinstance(node, ast.ClassDef):
        return ast.unparse(_without_body(node, []))
    members, others = [], []
    for child in node.body:
        if isinstance(child, ast.AnnAssign):
            members.append(child)
        elif isinstance(child, _DEFINITIONS):
            if child.name == "__init__" or child.name in attributes:
                members.append(_without_body(child, []))
            elif not child.name.startswith("_"):
                others.append(child.name)
    text = ast.unparse(_without_body(node, members))
    return f"{text}\n    # other methods: {', '.join(others)}" if others else text


def _without_body(node: ast.stmt, members: list[ast.stmt]) -> ast.stmt:
    """La definición con su descripción y esos miembros en lugar del cuerpo."""
    description = (ast.get_docstring(node) or "").split("\n\n")[0][:200]
    body = ([ast.Expr(ast.Constant(description))] if description else []) + members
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
