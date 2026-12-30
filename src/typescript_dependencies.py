"""De qué depende cada archivo de TypeScript o JavaScript, según sus `import` y `require`.

Como `src/dependencies.py`, con la misma interfaz: trabaja sobre los textos que le dan, nunca
ejecuta código y, cuando no se puede saber a qué se refiere algo, ni enseña una firma ni dice
que no existe.
"""
import json
import os
import posixpath
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from tree_sitter import Node

from src.dependencies import (MAX_CLASS_ATTRIBUTES, MAX_SIGNATURE_CHARS, MAX_VALUE_CHARS,
                              DependencyGraph, Imports)
from src.typescript_splitter import (CLASSES, FUNCTIONS, SCRIPT_EXTENSIONS, VARIABLES,
                                     node_text, parse)

_IMPLEMENTATIONS = (".ts", ".tsx", ".js", ".jsx")
_ORDER = (*_IMPLEMENTATIONS, ".d.ts")
# Lo que escribe el `import` puede no ser el archivo que hay: `./a.js` suele ser `a.ts`.
_WRITTEN = {".js": (".ts", ".tsx", ".d.ts", ".js"), ".jsx": (".tsx", ".jsx"),
            ".ts": (".ts",), ".tsx": (".tsx",)}
# Están en el disco, pero no se siguen.
_OTHER_EXTENSIONS = (".mjs", ".cjs", ".mts", ".cts", ".json", ".vue", ".svelte")
_NODE_BUILTINS = set("assert buffer child_process cluster console constants crypto dns events fs "
                     "http http2 https module net os path process punycode querystring readline "
                     "stream string_decoder timers tls tty url util vm worker_threads zlib".split())
_WRAPPERS = {"memo", "forwardRef", "React.memo", "React.forwardRef"}
_METHODS = ("method_definition", "method_signature", "abstract_method_signature")
_SCOPES = {*FUNCTIONS, *CLASSES, *_METHODS, "statement_block", "switch_body", "for_statement",
           "for_in_statement", "catch_clause", "function_signature", "function_type",
           "constructor_type", "construct_signature", "call_signature",
           "interface_declaration", "type_alias_declaration"}
# Módulos CommonJS y ampliaciones de tipos: pueden tener nombres que no se ven.
_HIDDEN_NAMES = re.compile(r"\bmodule\s*[.\[]|\bexports\s*[.\[]|\bdeclare\s+(?:module|global)\b")
_DYNAMIC = re.compile(r"\b(?:require|import)\s*\(")
# Lo que queda sin cerrar se consume hasta el final: si no, un archivo hostil tarda minutos.
_JSONC = re.compile(r'("(?:\\.|[^"\\\n])*"?)|//[^\n]*|/\*.*?(?:\*/|\Z)', re.S)
_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\\n])*"?)|,(?=\s*[}\]])')


class Target(NamedTuple):
    """A qué se refiere un `import`. `kind`: "files" (`value` es el archivo), "external",
    "unresolved", "ambiguous" o "unread"."""
    kind: str
    value: str


class Options(NamedTuple):
    """Lo que dice el tsconfig más cercano."""
    paths: dict[str, list[str]]
    paths_folder: str
    base_url: str | None
    unknown: bool  # puede haber opciones que no se ven
    moves: bool    # un import relativo puede buscar en otro sitio (`rootDirs`)


class Declaration(NamedTuple):
    statement: Node  # con su `export`
    item: Node       # la declaración o, en `const a = …`, solo lo de `a`


class Module:
    def __init__(self):
        self.declarations: dict[str, list[Declaration]] = {}
        self.imports: dict[str, tuple[str, str]] = {}  # nombre -> (de dónde, qué; "*": todo)
        self.requests: list[tuple[str, list[str]]] = []  # cada import y los nombres que pide
        self.exports: dict[str, tuple] = {}
        self.stars: list[str] = []
        self.exports_es = self.opaque = self.broken = False
        self.root: Node | None = None
        self.reassigned: set[str] | None = None


class Symbol(NamedTuple):
    kind: str  # "definition", "module", "missing" o "unknown"
    path: str = ""
    name: str = ""


UNKNOWN, MISSING = Symbol("unknown"), Symbol("missing")


@dataclass
class Definition:
    path: str
    name: str
    start_line: int
    end_line: int
    body: str
    declarations: list[Declaration]
    used: set[str]  # miembros que usa el código preguntado

    def signature(self, shown: list[tuple[int, int]] = ()) -> str | None:
        """La declaración sin el cuerpo, sin repetir las líneas `shown`; None si no queda nada."""
        def is_shown(node: Node) -> bool:
            first, last = node.start_point[0] + 1, node.end_point[0] + 1
            return any(start <= first and last <= end for start, end in shown)

        overlapping = any(a <= self.end_line and self.start_line <= b for a, b in shown)
        is_class = any(_class_of(d) is not None for d in self.declarations)
        if overlapping and (not is_class
                            or all(is_shown(d.statement) for d in self.declarations)):
            return None
        texts = []
        for declaration in self.declarations:
            text = (_class_signature(declaration, self.used, is_shown, overlapping)
                    if _class_of(declaration) is not None else _signature(declaration))
            if text is None:
                return None
            texts.append(_description(declaration.statement) + text)
        text = "\n".join(texts)
        return text[:MAX_SIGNATURE_CHARS] + " …" if len(text) > MAX_SIGNATURE_CHARS else text


class TypeScriptGraph:
    """`files`: ruta relativa (con `/`) -> texto, o None si no se lee. De ellos se analizan los de
    código, y los `.json` dicen cómo se resuelven los alias. `root` solo sirve para mirar qué
    nombres hay en sus carpetas cuando algo no está entre los archivos leídos."""

    def __init__(self, files: dict[str, str | None], root: Path | None = None):
        self.sources = {p: t for p, t in files.items() if p.lower().endswith(SCRIPT_EXTENSIONS)}
        self.configs = {p: t for p, t in files.items() if p.lower().endswith(".json")}
        self.root = root
        self.broken: set[str] = set()
        self.ambiguous: dict[str, list[str]] = {}
        self._modules: dict[str, Module] = {}
        self._targets: dict[tuple[str, str], Target] = {}
        self._options: dict[str, Options] = {}
        self._loaded: dict[str, dict] = {}
        self._listings: dict[str, dict[str, bool] | None] = {}
        self._own_packages, self._libraries = set(), set()
        for path, text in self.configs.items():
            if posixpath.basename(path) == "package.json":
                data = _json(text) or {}
                if isinstance(data.get("name"), str):
                    self._own_packages.add(data["name"])
                for key in ("dependencies", "devDependencies", "peerDependencies"):
                    if isinstance(data.get(key), dict):
                        self._libraries.update(data[key])

    # --- consultas ---

    def imports(self, path: str) -> Imports:
        """Las dependencias directas de un archivo."""
        found = Imports()
        for specifier, names in self._module(path).requests:
            kind, value = self._resolve(path, specifier)
            if kind != "files":
                getattr(found, kind).append(value)
            elif self.sources[value] is None:
                found.unread.append(value)
            elif value != path:
                found.files.append(value)
                found.unresolved += [f"{name} (no está definido en {value})" for name in names
                                     if self._lookup(value, name) == MISSING]
        for values in (found.files, found.external, found.unresolved, found.ambiguous,
                       found.unread):
            values[:] = dict.fromkeys(values)
        if found.ambiguous:
            self.ambiguous[path] = found.ambiguous
        return found

    dependencies = DependencyGraph.dependencies
    dependents = DependencyGraph.dependents

    def used_definitions(self, path: str, lines: list[tuple[int, int]] | None = None
                         ) -> list[Definition]:
        """Lo definido en otros archivos que usa el código de `path` (o solo esas líneas),
        en el orden en que aparece."""
        references, attributes = self._references(path, lines)
        found: dict[tuple[str, str], Definition] = {}
        for (specifier, imported), rest in references:
            kind, value = self._resolve(path, specifier)
            if kind != "files" or self.sources[value] is None:
                continue
            rest = list(rest)
            if imported == "*":  # sin atributo: `module.exports = …` usado tal cual
                symbol = self._lookup(value, rest.pop(0) if rest else "default")
            else:
                symbol = self._lookup(value, imported)
            while symbol.kind == "module" and rest:
                symbol = self._lookup(symbol.path, rest.pop(0))
            if symbol.kind == "definition" and symbol.path != path:
                self._describe(found, symbol, attributes)
        return list(found.values())

    # --- a qué se refiere un import ---

    def _resolve(self, path: str, specifier: str) -> Target:
        key = posixpath.dirname(path), specifier
        if key not in self._targets:
            self._targets[key] = self._search(*key)
        return self._targets[key]

    def _search(self, folder: str, specifier: str) -> Target:
        if specifier.startswith("node:"):
            return Target("external", specifier)
        if "?" in specifier:  # lo trata una herramienta (`?raw`, `?react`): no es el módulo
            return Target("ambiguous", specifier)
        if specifier in (".", "..") or specifier.startswith(("./", "../")):
            if "\\" in specifier or ":" in specifier:
                return Target("ambiguous", specifier)
            base = _inside(folder, specifier)
            if base is None or "node_modules" in base.split("/"):
                return Target("external", specifier)
            return (self._file(base, specifier.endswith("/"))
                    or self._not_found(folder, base, specifier))
        if specifier.startswith(("#", "/")):
            return Target("ambiguous", specifier)
        parts = specifier.split("/")
        package = "/".join(parts[:2 if specifier.startswith("@") else 1])
        paths, paths_folder, base_url, unknown, _ = self._options_for(folder)
        matched = _match(paths, specifier)
        if matched:
            pattern, targets = matched
            candidates = [c for c in (_inside(paths_folder, t) for t in targets)
                          if c is not None and "node_modules" not in c.split("/")]
            for candidate in candidates:
                if target := self._file(candidate):
                    return target
            if pattern != "*":  # el alias es del proyecto, aunque no se vea a qué lleva
                there = [c for c in candidates
                         if posixpath.basename(c) in (self._names_in(posixpath.dirname(c)) or {})]
                return Target("unread" if there else "ambiguous", there[0] if there else specifier)
        if base_url is not None:
            base = _inside(base_url, specifier)
            if base is not None and (target := self._file(base)):
                if package in self._libraries or package in _NODE_BUILTINS:
                    return Target("ambiguous", specifier)
                return target
        if package in self._own_packages or specifier.startswith(("@/", "~")) or (
                unknown and package not in self._libraries):
            return Target("ambiguous", specifier)
        return Target("external", package)

    def _file(self, base: str, folder_only: bool = False) -> Target | None:
        """El archivo de código al que lleva esa ruta; ambiguo si puede ser más de uno."""
        stem, extension = posixpath.splitext(base)
        groups = []
        if not folder_only and base:
            if extension in _WRITTEN:
                groups.append([stem + e for e in _WRITTEN[extension]])
            groups.append([base + e for e in _ORDER])
        groups.append([posixpath.join(base, "index") + e for e in _ORDER])
        for group in groups:
            there = [c for c in group if c in self.sources]
            there = [c for c in there if not c.endswith(".d.ts")] or there
            if there:
                return Target("files", there[0]) if len(there) == 1 else Target("ambiguous", base)
        return None

    def _not_found(self, folder: str, base: str, specifier: str) -> Target:
        """Solo se niega si en su carpeta no hay nada que pueda serlo ni configuración que lo
        lleve a otro sitio."""
        parent, name = posixpath.split(base)
        there = self._names_in(parent)
        if not base or there is None:
            return Target("ambiguous", specifier)
        if name in there:
            return (Target("ambiguous", specifier) if there[name]  # una carpeta
                    else Target("unread", base))
        for ending in (*_ORDER, *_OTHER_EXTENSIONS):
            if there.get(name + ending) is False:
                return Target("unread", base + ending)
        stem, extension = posixpath.splitext(name)
        stem = (stem if extension in (*_ORDER, *_OTHER_EXTENSIONS) else name).casefold()
        options = self._options_for(folder)
        may_be = any(other.casefold() == name.casefold() or other.casefold().startswith(f"{stem}.")
                     for other in there)
        if may_be or options.moves or options.unknown:
            return Target("ambiguous", specifier)
        return Target("unresolved", specifier)

    def _names_in(self, folder: str) -> dict[str, bool] | None:
        """Lo que hay en una carpeta del proyecto (nombre -> si es carpeta); None si no se puede
        mirar. Lo que escribe el `import` nunca llega al disco: solo se compara con los nombres
        que da cada carpeta, así que no se puede salir del proyecto ni consultar la red."""
        if folder not in self._listings:
            read = {posixpath.basename(p): False for p in (*self.sources, *self.configs)
                    if posixpath.dirname(p) == folder}
            there = self._scan(folder)
            self._listings[folder] = None if there is None else {**read, **there}
        return self._listings[folder]

    def _scan(self, folder: str) -> dict[str, bool] | None:
        if not self.root:
            return {}
        current = os.fspath(self.root)
        try:
            for part in filter(None, folder.split("/")):
                with os.scandir(current) as entries:
                    matches = [e for e in entries if e.name.casefold() == part.casefold()]
                if not matches:
                    return {}
                entry = next((e for e in matches if e.name == part), matches[0])
                if _is_link(entry):
                    return None
                if not entry.is_dir(follow_symlinks=False):
                    return {}
                current = entry.path
            with os.scandir(current) as entries:
                return {e.name: e.is_dir(follow_symlinks=False) for e in entries}
        except OSError:
            return None

    # --- tsconfig ---

    def _options_for(self, folder: str) -> Options:
        if folder not in self._options:
            config = next((c for c in (posixpath.join(folder, name)
                                       for name in ("tsconfig.json", "jsconfig.json"))
                           if c in self.configs), None)
            if config is None and folder:
                self._options[folder] = self._options_for(posixpath.dirname(folder))
                return self._options[folder]
            options = self._load(config, set()) if config else {}
            paths, paths_folder = options.get("paths", ({}, ""))
            base_url = options.get("baseUrl")
            self._options[folder] = Options(
                paths, paths_folder if base_url is None else base_url, base_url,
                options.get("unknown", False), options.get("moves", False))
        return self._options[folder]

    def _load(self, config: str, seen: set[str]) -> dict:
        """Las opciones que importan de un tsconfig, contando las que hereda."""
        if config in seen or len(seen) > 20:
            return {"unknown": True}
        if config not in self._loaded:
            self._loaded[config] = self._parse_config(config, seen | {config})
        return self._loaded[config]

    def _parse_config(self, config: str, seen: set[str]) -> dict:
        data = _json(self.configs.get(config))
        if data is None:
            if self.configs.get(config) is not None:
                self.broken.add(config)
            return {"unknown": True}
        folder = posixpath.dirname(config)
        options: dict = {}
        extends = data.get("extends")
        for parent in extends if isinstance(extends, list) else [extends]:
            # Los de un paquete (`@tsconfig/node20`) no pueden apuntar a archivos del proyecto.
            if isinstance(parent, str) and parent.startswith("."):
                target = self._config_at(folder, parent)
                options.update(self._load(target, seen) if target else {"unknown": True})
        compiler = data.get("compilerOptions")
        compiler = compiler if isinstance(compiler, dict) else {}
        if "rootDirs" in compiler or "moduleSuffixes" in compiler:
            options["moves"] = True
        if "baseUrl" in compiler:
            value = compiler["baseUrl"]
            base_url = _inside(folder, value) if isinstance(value, str) else None
            if base_url is None:
                options["unknown"] = True
            else:
                options["baseUrl"] = base_url
        if "paths" in compiler:
            paths = compiler["paths"]
            if isinstance(paths, dict) and all(
                    isinstance(v, list) and all(isinstance(t, str) for t in v)
                    for v in paths.values()):
                options["paths"] = paths, folder
            else:
                options["unknown"] = True
        referenced = self._referenced(folder, data.get("references"), seen)
        if any(r.get("moves") or r.get("unknown") for r in referenced):
            options["moves"] = True
        if "paths" not in options and "baseUrl" not in options:
            options.update(_aliases_of(referenced))
        return options

    def _referenced(self, folder: str, references, seen: set[str]) -> list[dict]:
        loaded = []
        for reference in references if isinstance(references, list) else []:
            path = reference.get("path") if isinstance(reference, dict) else None
            target = self._config_at(folder, path) if isinstance(path, str) else None
            loaded.append(self._load(target, seen) if target else {"unknown": True})
        return loaded

    def _config_at(self, folder: str, path: str) -> str | None:
        target = _inside(folder, path)
        if target is None:
            return None
        candidates = (target, f"{target}.json", posixpath.join(target, "tsconfig.json"))
        return next((c for c in candidates if c in self.configs), None)

    # --- qué tiene cada archivo ---

    def _module(self, path: str) -> Module:
        if path not in self._modules:
            self._modules[path] = module = Module()
            text = self.sources.get(path)
            if text is not None:
                self._read(path, text, module)
        return self._modules[path]

    def _read(self, path: str, text: str, module: Module) -> None:
        module.root = parse(path, text)
        module.broken = module.root.has_error
        if module.broken:
            self.broken.add(path)
        # En un `.d.ts` se exporta todo lo declarado, lleve o no `export`.
        module.opaque = path.endswith(".d.ts") or bool(_HIDDEN_NAMES.search(text))
        for statement in module.root.children:
            if statement.type == "import_statement":
                specifier, bindings = _imported(statement)
                if specifier is not None:
                    module.imports.update({n: (specifier, what) for n, what in bindings.items()})
                    module.requests.append((specifier, [w for w in bindings.values() if w != "*"]))
                continue
            if statement.type == "export_statement" and _read_export(module, statement):
                continue
            for name, declaration in _declarations(statement):
                module.declarations.setdefault(name, []).append(declaration)
            variables = (statement.child_by_field_name("declaration")
                         if statement.type == "export_statement" else statement)
            if variables is not None and variables.type in VARIABLES:
                for declarator in variables.named_children:
                    module.imports.update(_required(declarator))
            _read_commonjs(module, statement)
        if _DYNAMIC.search(text) or module.broken:
            for node in _walk(module.root):
                specifier = _dynamic_specifier(node)
                if specifier is not None:
                    module.requests.append((specifier, []))
                elif module.broken and node.type == "import_statement" and node.parent != module.root:
                    specifier = _imported(node)[0]
                    if specifier is not None:
                        module.requests.append((specifier, []))

    def _lookup(self, path: str, name: str) -> Symbol:
        """Qué es `name` entre lo que exporta `path`, siguiendo las reexportaciones."""
        pending, seen, candidates = [(path, name)], set(), set()

        def follow(origin: str, specifier: str, what: str) -> bool:
            kind, value = self._resolve(origin, specifier)
            if kind != "files" or self.sources[value] is None:
                return False
            if what == "*":
                candidates.add(Symbol("module", value))
            else:
                pending.append((value, what))
            return True

        while pending:
            item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            path, name = item
            module = self._module(path)
            if module.broken:
                return UNKNOWN
            entry = module.exports.get(name)
            if entry is None:
                if name != "default" and not all(follow(path, s, name) for s in module.stars):
                    return UNKNOWN
                if module.opaque or not module.exports_es:
                    return UNKNOWN
            elif entry[0] == "from":
                if not follow(path, *entry[1:]):
                    return UNKNOWN
            elif entry[1] in module.imports:  # `const a = require(…)` no es la definición
                if not follow(path, *module.imports[entry[1]]):
                    return UNKNOWN
            elif entry[1] in module.declarations:
                candidates.add(Symbol("definition", path, entry[1]))
            else:
                return UNKNOWN
        if not candidates:
            return MISSING
        return candidates.pop() if len(candidates) == 1 else UNKNOWN

    # --- lo que usa el código ---

    def _references(self, path: str, lines: list[tuple[int, int]] | None) -> tuple[list, set[str]]:
        """Los usos de algo importado, `((de dónde, qué), atributos)`, sin los nombres tapados por
        uno local, y los atributos que se usan de cualquier objeto."""
        module = self._module(path)
        uses, attributes = [], set()
        pending = [(module.root, module.imports)] if module.root else []
        hidden = _hidden_names(module.root) if module.root else set()
        while pending:
            node, scope = pending.pop()
            kind = node.type
            if kind == "import_statement" or (
                    kind == "export_statement" and node.child_by_field_name("source")):
                continue
            inside = lines is None or any(
                start <= node.start_point[0] + 1 <= end for start, end in lines)
            if kind in _SCOPES:
                declared = _declared(node)
                if declared:
                    scope = {**scope, **declared}
            if kind == "property_identifier" and inside and node.parent.type == "member_expression":
                attributes.add(node_text(node))
            if kind in ("identifier", "type_identifier", "shorthand_property_identifier",
                        "member_expression", "nested_type_identifier") and not _is_html_tag(node):
                dotted = _dotted(node)
                if dotted:
                    first, *rest = dotted
                    if inside:
                        attributes.update(rest)
                        if scope.get(first) and first not in hidden:
                            uses.append((scope[first], tuple(rest)))
                    continue
            pending += [(child, scope) for child in reversed(node.named_children)]
        return list(dict.fromkeys(uses)), attributes

    def _describe(self, found: dict, symbol: Symbol, attributes: set[str]) -> None:
        path, name = symbol.path, symbol.name
        if (path, name) in found:
            return
        module = self._module(path)
        declarations = module.declarations[name]
        overloads = [d for d in declarations if d.item.type == "function_signature"]
        values = [d for d in declarations if d not in overloads and d.item.type in (
            "variable_declarator", "function_declaration", "generator_function_declaration",
            "class_declaration", "abstract_class_declaration")]
        if len(values) > 1 and not overloads:
            return  # redeclarado: no se sabe cuál vale
        if any(d.item.parent.type not in VARIABLES or d.item.parent.children[0].type != "const"
               for d in values):
            if module.reassigned is None:
                module.reassigned = _reassigned_names(module.root)
            if name in module.reassigned:
                return
        declarations = overloads or declarations
        text = self.sources[path].replace("\r\n", "\n").split("\n")
        start = min(d.statement.start_point[0] for d in declarations) + 1
        end = max(d.statement.end_point[0] for d in declarations) + 1
        found[path, name] = Definition(path, name, start, end, "\n".join(text[start - 1:end]),
                                       declarations, attributes)
        self._describe_ancestors(found, path, declarations[0], attributes)

    def _describe_ancestors(self, found: dict, path: str, declaration: Declaration,
                            attributes: set[str]) -> None:
        """Las clases base que tienen los miembros usados y que la clase no tiene."""
        node = _class_of(declaration)
        if node is None:
            return
        missing = attributes - _member_names(node)
        seen: set[Symbol] = set()
        while missing and (base := _base_of(node)):
            first, *rest = base
            module = self._module(path)
            if first in module.declarations:
                symbol = Symbol("definition", path, first)
            elif first in module.imports:
                specifier, what = module.imports[first]
                kind, value = self._resolve(path, specifier)
                if kind != "files" or self.sources[value] is None:
                    return
                what = rest.pop(0) if what == "*" and rest else what
                symbol = self._lookup(value, what)
            else:
                return
            if symbol.kind != "definition" or symbol in seen:
                return
            seen.add(symbol)
            path = symbol.path
            node = _class_of(self._module(path).declarations[symbol.name][0])
            if node is None:
                return
            if missing & _member_names(node):
                self._describe(found, symbol, attributes)
                return


def _aliases_of(referenced: list[dict]) -> dict:
    """Las plantillas de Vite dejan los alias en el tsconfig referenciado, no en el propio."""
    found = []
    for options in referenced:
        aliases = {k: v for k, v in options.items() if k in ("paths", "baseUrl")}
        if aliases and aliases not in found:
            found.append(aliases)
    if len(found) > 1:
        return {"unknown": True}
    return found[0] if found else {}


def _is_link(entry: os.DirEntry) -> bool:
    """Enlaces y junctions: pueden llevar fuera del proyecto."""
    attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    return entry.is_symlink() or bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _walk(root: Node):
    """Todos los nodos, sin recursión: hay código muy anidado."""
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending += reversed(node.named_children)


def _string(node: Node | None) -> str | None:
    """El texto de un literal; None si no lo es o se arma al vuelo."""
    if node is None or node.type not in ("string", "template_string") or any(
            child.type == "template_substitution" for child in node.named_children):
        return None
    return node_text(node)[1:-1]


def _dynamic_specifier(node: Node) -> str | None:
    """De dónde traen `require("x")` e `import("x")`."""
    if node.type != "call_expression":
        return None
    function = node.child_by_field_name("function")
    if function.type != "import" and node_text(function) != "require":
        return None
    arguments = node.child_by_field_name("arguments").named_children
    return _string(arguments[0]) if arguments else None


def _imported(statement: Node) -> tuple[str | None, dict[str, str]]:
    """De dónde trae un `import` y qué nombre deja para cada cosa."""
    specifier = _string(statement.child_by_field_name("source"))
    bindings: dict[str, str] = {}
    for child in statement.named_children:
        if child.type == "import_require_clause":
            specifier = _string(child.child_by_field_name("source"))
            bindings[node_text(child.named_children[0])] = "*"
        if child.type != "import_clause":
            continue
        for part in child.named_children:
            if part.type == "identifier":
                bindings[node_text(part)] = "default"
            elif part.type == "namespace_import":
                bindings[node_text(part.named_children[0])] = "*"
            elif part.type == "named_imports":
                for item in part.named_children:
                    if item.type == "import_specifier":
                        name = item.child_by_field_name("name")
                        alias = item.child_by_field_name("alias") or name
                        bindings[node_text(alias)] = node_text(name).strip("\"'")
    return specifier, bindings


def _required(declarator: Node) -> dict[str, tuple[str, str]]:
    """Lo que liga `const x = require(…)` o `const {a, b: c} = await import(…)`."""
    if declarator.type != "variable_declarator":
        return {}
    value, member = declarator.child_by_field_name("value"), "*"
    if value and value.type == "await_expression":
        value = value.named_children[0]
    if value and value.type == "member_expression":
        value, member = value.child_by_field_name("object"), node_text(
            value.child_by_field_name("property"))
    specifier = _dynamic_specifier(value) if value else None
    if specifier is None:
        return {}
    pattern = declarator.child_by_field_name("name")
    if pattern.type == "identifier":
        return {node_text(pattern): (specifier, member)}
    bindings = {}
    if pattern.type == "object_pattern" and member == "*":
        for item in pattern.named_children:
            if item.type == "shorthand_property_identifier_pattern":
                bindings[node_text(item)] = specifier, node_text(item)
            elif item.type == "pair_pattern":
                alias = item.child_by_field_name("value")
                if alias.type == "identifier":
                    bindings[node_text(alias)] = specifier, node_text(
                        item.child_by_field_name("key"))
    return bindings


def _pattern_names(node: Node) -> list[str]:
    """Los nombres que liga un parámetro o un patrón (sin lo que digan sus tipos)."""
    return [node_text(n) for n in _walk(node)
            if n.type in ("identifier", "shorthand_property_identifier_pattern")
            and not _only_used(n, node)]


# Dónde va, dentro de un patrón, el valor por defecto.
_DEFAULTS = {"required_parameter": "value", "optional_parameter": "value",
             "assignment_pattern": "right", "object_assignment_pattern": "right"}


def _only_used(node: Node, pattern: Node) -> bool:
    """Si ese nombre del patrón no se liga: está en un tipo o en un valor por defecto."""
    while node != pattern:
        parent = node.parent
        field = _DEFAULTS.get(parent.type)
        if node.type == "type_annotation" or (field and parent.child_by_field_name(field) == node):
            return True
        node = parent
    return False


def _declarations(statement: Node) -> list[tuple[str, Declaration]]:
    """Lo que declara una sentencia, con el nombre de cada cosa."""
    node = statement
    if node.type == "export_statement":
        node = node.child_by_field_name("declaration")
    if node is not None and node.type in ("ambient_declaration", "expression_statement"):
        node = node.named_children[0] if node.named_children else None
    if node is None:
        return []
    if node.type in VARIABLES:
        return [(name, Declaration(statement, declarator))
                for declarator in node.named_children if declarator.type == "variable_declarator"
                for name in _pattern_names(declarator.child_by_field_name("name"))
                # Lo desestructurado existe, pero no se sabe qué es: no se puede enseñar.
                if declarator.child_by_field_name("name").type == "identifier"]
    name = node.child_by_field_name("name")
    return [(node_text(name), Declaration(statement, node))] if name else []


def _read_export(module: Module, statement: Node) -> bool:
    """Apunta lo que exporta. False si además declara algo que hay que leer como sentencia."""
    module.exports_es = True
    tokens = {child.type for child in statement.children}
    specifier = _string(statement.child_by_field_name("source"))
    clause = next((c for c in statement.named_children
                   if c.type in ("export_clause", "namespace_export")), None)
    names = []
    if clause is not None and clause.type == "namespace_export":
        module.exports[node_text(clause.named_children[0])] = "from", specifier, "*"
    elif clause is not None:
        for item in clause.named_children:
            if item.type != "export_specifier":
                continue
            name = node_text(item.child_by_field_name("name")).strip("\"'")
            alias = item.child_by_field_name("alias")
            exported = node_text(alias).strip("\"'") if alias else name
            names.append(name)
            module.exports[exported] = (("local", name) if specifier is None
                                        else ("from", specifier, name))
    elif specifier is not None:
        module.stars.append(specifier)
    if specifier is not None:
        module.requests.append((specifier, [n for n in names if n != "*"]))
        return True
    if clause is not None:
        return True
    if "=" in tokens:
        module.opaque = True
        return True
    value = statement.child_by_field_name("value")
    if value is not None:
        _read_default(module, statement, value)
        return True
    declared = _declarations(statement)
    declaration = statement.child_by_field_name("declaration")
    if declaration is not None and (any("." in name for name, _ in declared) or any(
            d.child_by_field_name("name").type != "identifier" for d in declaration.named_children
            if d.type == "variable_declarator")):
        module.opaque = True  # `namespace A.B` o `const {a} = x`: exportan lo que no se ve
    for name, _ in declared:
        module.exports["default" if "default" in tokens else name] = "local", name
    if not declared:
        node = statement.child_by_field_name("declaration")
        if node is not None and "default" in tokens:  # clase o función sin nombre
            module.declarations["default"] = [Declaration(statement, node)]
            module.exports["default"] = "local", "default"
        else:
            module.opaque = True
    return False


def _read_default(module: Module, statement: Node, value: Node) -> None:
    """`export default <expresión>`."""
    if value.type == "call_expression" and node_text(
            value.child_by_field_name("function")) in _WRAPPERS:
        inner = value.child_by_field_name("arguments").named_children[:1]
        if inner and inner[0].type == "identifier":
            value = inner[0]
    if value.type == "identifier":
        module.exports["default"] = "local", node_text(value)
        return
    module.exports["default"] = "local", "default"
    # Lo que devuelve cualquier otra llamada no se sabe qué es.
    wrapped = value.type == "call_expression" and node_text(
        value.child_by_field_name("function")) not in _WRAPPERS
    if not wrapped:
        module.declarations["default"] = [Declaration(statement, value)]


def _read_commonjs(module: Module, statement: Node) -> None:
    """`module.exports = a`, `module.exports = {a, b: c}` y `exports.a = b`."""
    if statement.type != "expression_statement" or not statement.named_children:
        return
    assignment = statement.named_children[0]
    if assignment.type != "assignment_expression":
        return
    left = _dotted(assignment.child_by_field_name("left"))
    right = assignment.child_by_field_name("right")
    if not left or left[0] not in ("module", "exports"):
        return
    name = left[1:]
    if left[0] == "module":
        if name[:1] != ["exports"]:
            return
        name = name[1:]
    module.exports.pop(name[0] if name else "default", None)  # la última asignación manda
    if right.type == "identifier":
        module.exports[name[0] if name else "default"] = "local", node_text(right)
    elif not name and right.type == "object":
        for item in right.named_children:
            if item.type == "shorthand_property_identifier":
                module.exports[node_text(item)] = "local", node_text(item)
            elif item.type == "pair" and item.child_by_field_name("value").type == "identifier":
                module.exports[node_text(item.child_by_field_name("key"))] = (
                    "local", node_text(item.child_by_field_name("value")))


def _declared(scope: Node) -> dict:
    """Los nombres locales de un bloque: None si tapan al del módulo, o lo que importan."""
    names: dict = {}
    for field in ("parameters", "parameter", "left", "type_parameters"):
        node = scope.child_by_field_name(field)
        if node is None:
            continue
        if field == "type_parameters":
            names.update({node_text(n.child_by_field_name("name")): None
                          for n in node.named_children if n.type == "type_parameter"})
        else:
            names.update(dict.fromkeys(_pattern_names(node)))
    if scope.type in (*FUNCTIONS, *CLASSES):  # el nombre propio de una función o clase anónima
        name = scope.child_by_field_name("name")
        if name is not None and scope.type in ("function_expression", "generator_function", "class"):
            names[node_text(name)] = None
    if scope.type in ("statement_block", "switch_body", "for_statement"):
        statements = list(scope.named_children)
        if scope.type == "switch_body":
            statements = [s for case in statements for s in case.named_children]
        for statement in statements:
            names.update({name: None for name, _ in _declarations(statement)})
            if statement.type in VARIABLES:
                for declarator in statement.named_children:
                    if declarator.type == "variable_declarator":
                        pattern = declarator.child_by_field_name("name")
                        required = _required(declarator)
                        names.update({n: required.get(n) for n in _pattern_names(pattern)})
    return names


def _dotted(node: Node) -> list[str] | None:
    parts = []
    while node.type in ("member_expression", "nested_type_identifier"):
        last = node.child_by_field_name("property") or node.child_by_field_name("name")
        parts.append(node_text(last))
        node = node.child_by_field_name("object") or node.child_by_field_name("module")
    if node.type not in ("identifier", "type_identifier", "shorthand_property_identifier"):
        return None
    return [node_text(node), *reversed(parts)]


def _is_html_tag(node: Node) -> bool:
    return (node.type == "identifier" and node.parent.type.startswith("jsx_")
            and node.parent.type != "jsx_expression" and node.text[:1].islower())


def _reassigned_names(root: Node) -> set[str]:
    names: set[str] = set()
    for node in _walk(root):
        if node.type in ("assignment_expression", "augmented_assignment_expression"):
            left = node.child_by_field_name("left")
            if left.type in ("identifier", "array_pattern", "object_pattern"):
                names.update(_pattern_names(left))
    return names


def _hidden_names(root: Node) -> set[str]:
    """Los nombres que no se ciñen a su bloque o no se sabe a cuál: si coinciden con uno
    importado, en todo el archivo se calla."""
    names: set[str] = set()
    for node in _walk(root):
        if node.type == "variable_declaration" and node.parent.type not in ("program",
                                                                          "export_statement"):
            for declarator in node.named_children:
                if declarator.type == "variable_declarator":
                    names.update(_pattern_names(declarator.child_by_field_name("name")))
        elif node.type in ("infer_type", "mapped_type_clause"):
            names.update(node_text(c) for c in node.named_children[:1])
        elif node.type == "index_signature":
            names.update(node_text(c) for c in node.named_children if c.type == "identifier")
    return names


def _class_of(declaration: Declaration) -> Node | None:
    node = declaration.item
    if node.type == "variable_declarator":
        node = node.child_by_field_name("value")
    return node if node is not None and node.type in CLASSES else None


def _base_of(node: Node) -> list[str] | None:
    for heritage in node.named_children:
        if heritage.type == "class_heritage":
            for clause in heritage.named_children:
                if clause.type == "extends_clause":  # TypeScript
                    return _dotted(clause.child_by_field_name("value"))
                if clause.type != "implements_clause":  # JavaScript
                    return _dotted(clause)
    return None


def _member_name(member: Node) -> str:
    name = member.child_by_field_name("name") or member.child_by_field_name("property")
    return node_text(name) if name else ""


def _member_names(node: Node) -> set[str]:
    return {_member_name(m) for m in node.child_by_field_name("body").named_children}


def _until(outer: Node, node: Node) -> str:
    """El texto de `outer` hasta donde empieza `node`."""
    return outer.text[:node.start_byte - outer.start_byte].decode(errors="replace").replace(
        "\r\n", "\n").rstrip()


def _signature(declaration: Declaration) -> str:
    statement, item = declaration
    value = item.child_by_field_name("value") if item.type == "variable_declarator" else item
    function, wrapped = value, False
    while function is not None and function.type == "call_expression" and node_text(
            function.child_by_field_name("function")) in _WRAPPERS:
        arguments = function.child_by_field_name("arguments").named_children
        function, wrapped = (arguments[0] if arguments else None), True
    prefix, whole = "", statement
    if item.type == "variable_declarator":
        declarators = [c for c in item.parent.named_children if c.type == "variable_declarator"]
        if len(declarators) > 1:  # solo lo suyo: los demás son otra cosa
            prefix, whole = _until(statement, declarators[0]) + " ", item
    if function is not None and function.type in FUNCTIONS:
        head = prefix + _until(whole, function.child_by_field_name("body"))
        short = wrapped or function.type == "arrow_function"
        return f"{head} …" if short else head
    text = prefix + node_text(whole)
    return f"{text.rstrip(';')};" if item.type == "function_signature" else text


def _class_signature(declaration: Declaration, used: set[str], is_shown, overlapping: bool
                     ) -> str | None:
    """La cabecera, los campos, el constructor y los métodos que se usan; el resto, nombrado."""
    node = _class_of(declaration)
    body = node.child_by_field_name("body")
    members, others, fields = [], [], 0
    for member in body.named_children:
        name = _member_name(member)
        if not name:
            continue
        is_method = member.type in _METHODS
        private = name.startswith(("#", "_")) or any(
            c.type == "accessibility_modifier" and node_text(c) == "private"
            for c in member.children)
        if is_method and name != "constructor" and name not in used:
            if not private:
                others.append(name)
            continue
        if is_shown(member):
            continue
        value = member.child_by_field_name("body" if is_method else "value")
        if not is_method:
            fields += 1
            if fields > MAX_CLASS_ATTRIBUTES:
                others.append(name)
                continue
            if value is not None and value.type in FUNCTIONS:
                members.append(_until(member, value.child_by_field_name("body")) + " …")
                continue
            if value is not None and len(value.text) <= MAX_VALUE_CHARS:
                value = None
            if value is not None:
                members.append(_until(member, value) + " ...")
                continue
        members.append(node_text(member) if value is None else _until(member, value))
    if overlapping and not members:
        return None
    if others:
        members.append(f"// other members: {', '.join(dict.fromkeys(others))}")
    head = _until(declaration.statement, body)
    return "\n".join([f"{head} {{", *(f"  {m}" for m in members), "}"])


def _description(statement: Node) -> str:
    """El primer párrafo del comentario `/** … */` que la precede."""
    previous = statement.prev_sibling
    if previous is None or previous.type != "comment" or not previous.text.startswith(b"/**"):
        return ""
    lines = [line.strip().lstrip("*").strip() for line in node_text(previous)[3:-2].split("\n")]
    paragraph = "\n".join(lines).strip().split("\n\n")[0].replace("\n", " ")[:200]
    return f"/** {paragraph} */\n" if paragraph else ""


def _inside(folder: str, path: str) -> str | None:
    """La ruta desde la raíz del proyecto; None si sale de él."""
    joined = posixpath.normpath(posixpath.join(folder, path))
    if joined == ".." or joined.startswith(("../", "/")):
        return None
    return "" if joined == "." else joined


def _match(paths: dict[str, list[str]], specifier: str) -> tuple[str, list[str]] | None:
    """El patrón de `paths` que vale (el exacto o el de prefijo más largo) y adónde lleva."""
    if specifier in paths:
        return specifier, paths[specifier]
    best = None
    for pattern in paths:
        head, star, tail = pattern.partition("*")
        if (star and len(specifier) >= len(head) + len(tail) and specifier.startswith(head)
                and specifier.endswith(tail) and (best is None or len(head) > best[0])):
            captured = specifier[len(head):len(specifier) - len(tail)]
            best = len(head), pattern, [t.replace("*", captured) for t in paths[pattern]]
    return best[1:] if best else None


def _json(text: str | None) -> dict | None:
    """JSON con comentarios y comas finales, como el de tsconfig."""
    if text is None:
        return None
    text = _JSONC.sub(lambda m: m[1] or " ", text)
    text = _TRAILING_COMMA.sub(lambda m: m[1] or "", text)
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None
