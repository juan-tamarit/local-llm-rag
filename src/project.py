"""El código del proyecto en el que se trabaja: se lee en cada pregunta y no se guarda en ningún sitio."""
import os
import re
import subprocess
from fnmatch import fnmatch
from itertools import zip_longest
from pathlib import Path

from rank_bm25 import BM25Plus

from src.dependencies import DependencyGraph
from src.embeddings.vector_store import chunk_to_payload
from src.generation.language import STOPWORDS
from src.ingestion.base import DocumentMetadata, ExtractedDocument, document_id_from_source
from src.processing.code_splitter import CodeSplitter
from src.processing.text_splitter import RecursiveTextSplitter
from src.retrieval.base import RetrievalResult
from src.retrieval.tokenizer import tokenize
from src.typescript_dependencies import TypeScriptGraph
from src.typescript_splitter import SCRIPT_EXTENSIONS, language_of, split

# Dependencias y cachés que se omiten fuera de git (y al actualizar la biblioteca),
# además de las carpetas ocultas y los entornos de Python.
IGNORED_DIRS = {"node_modules", "bower_components", "__pycache__", "site-packages", "venv"}
ENVIRONMENT_MARKS = ("pyvenv.cfg", "conda-meta")

# Lo que se busca sin que se pida. Con --archivo vale cualquier archivo de texto.
SEARCHED_EXTENSIONS = {".py", ".md", ".toml", *SCRIPT_EXTENSIONS}
# Lo que además se lee para seguir los import, sin buscar en ello: tsconfig y package.json.
CONFIG_EXTENSIONS = {".json"}
MAX_FILE_BYTES = 300_000
# Un fragmento mayor no dejaría sitio a los demás en el presupuesto. En bytes, porque fuera del
# alfabeto latino cada carácter cuesta varios tokens.
MAX_CHUNK_BYTES = 2000

# Nunca se leen, aunque se pidan expresamente o estén versionados. Se reconocen por el nombre.
SECRET_DIRS = {".git", ".ssh", ".aws", ".gnupg", ".kube", "secrets", ".secrets"}
SECRET_NAMES = (
    ".env", ".env.*", "*.env", ".envrc", "*.pem", "*.key", "*.pfx", "*.p12", "*.ppk", "*.jks",
    "*.keystore", "*.kdbx", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", ".netrc", "_netrc",
    ".pypirc", ".npmrc", ".git-credentials", ".pgpass", ".env-*", ".env_*", ".htpasswd",
    "*.tfvars", "*.tfvars.json", "*.tfstate", "*.tfstate.*", "*service-account*.json",
    "*service_account*.json",
)
# `secrets.py` o `credentials.toml` se excluyen siempre. Con esas palabras junto a otras
# (`credentials_form.py`, `secrets_prod.toml`) se lee el código, pero ningún otro archivo.
SECRET_WORDS = {"secret", "secrets", "credential", "credentials"}
CODE_EXTENSIONS_WITH_ANY_NAME = {".py", ".pyi", ".js", ".jsx", ".ts", ".tsx"}
# Sin transportes ni descargas: un `.git` preparado no puede hacer que listar ejecute órdenes.
GIT_SAFETY = {"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}
GIT_REDIRECTIONS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
# Fragmentos de los que salen las firmas cuando no se pide un archivo.
FOCUS_FRAGMENTS = 3
# Bastante más de las que caben en el contexto.
MAX_SIGNATURES = 30
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY")


class UnreadableFile(RuntimeError):
    """El mensaje dice por qué no se lee ese archivo."""


class ProjectRetriever:
    """Busca a la vez en el proyecto y, si los hay, en los manuales; se usa como HybridRetriever."""

    def __init__(self, root: Path, file: Path | None = None, manuals=None):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"No es una carpeta: {root}")
        self.manuals = manuals
        # Si no se puede leer, se avisa antes de cargar nada.
        self.file = resolve_file(self.root, file) if file else None
        self._files: dict[str, str | None] = {}
        self.requested: str | None = None  # el archivo pedido, si tiene algo que enseñar
        self.notices: list[str] = []  # lo que conviene contar de la última búsqueda
        # Se llama antes de cada archivo; si lanza, se deja de leer.
        self.before_each_file = lambda: None

    def search_hybrid(self, question: str, limit: int = 20, filters: dict | None = None
                      ) -> list[RetrievalResult]:
        """Alterna proyecto y manuales, para que ninguno acapare el presupuesto."""
        self.notices = []
        project = self._search_project(question, limit)
        if not project:
            self.notices.append(
                "No he encontrado en el proyecto nada relacionado con la pregunta. Usa palabras "
                "que aparezcan en el código o indica el archivo con --archivo.")
        manuals = (self.manuals.search_hybrid(question, limit=limit, filters=filters)
                   if self.manuals else [])
        merged = [r for pair in zip_longest(project, manuals) for r in pair if r]
        return merged[:limit] + self._search_dependencies(question, project)

    def _search_project(self, question: str, limit: int) -> list[RetrievalResult]:
        """Fragmentos del archivo pedido y los que comparten palabras con la pregunta."""
        chunks = self._read_chunks()
        asked = self.file.relative_to(self.root).as_posix() if self.file else None
        self.requested = asked if any(c["source"] == asked for c in chunks) else None
        if asked and not self.requested:
            self.notices.append(f"{asked} no tiene texto que enseñar.")
        if not chunks:
            return []
        # ponytail: búsqueda por palabras, sin sinónimos ni plurales ni traducción. Calcular
        # embeddings de un proyecto de varios cientos de archivos costaría minutos por pregunta.
        texts = [tokenize(f"{c['source']}\n{c['section'] or ''}\n{c['content']}") for c in chunks]
        words = set(tokenize(question)) - STOPWORDS
        scores = BM25Plus(texts).get_scores(list(words))
        ranked = sorted(
            (chunk["source"] != asked, -score, chunk["source"], chunk["start_line"], i)
            for i, (chunk, text, score) in enumerate(zip(chunks, texts, scores))
            if chunk["source"] == asked or not words.isdisjoint(text)
        )
        results: list[RetrievalResult] = []
        for _, negative_score, *_, i in ranked:
            if len(results) == limit:
                break
            chunk = chunks[i]
            if any(_repeats(chunk, r.payload) for r in results):
                continue
            if chunk["source"] == asked:
                chunk = {**chunk, "requested": True}  # entra en el contexto aunque haya que cortarlo
            results.append(RetrievalResult(chunk["chunk_id"], -negative_score, chunk))
        return results

    def _search_dependencies(self, question: str, project: list[RetrievalResult]
                             ) -> list[RetrievalResult]:
        """Lo que importa el código preguntado y no se lee, y las firmas de lo que usa."""
        focus: dict[str, list | None] = {}
        if self.requested:
            focus = {self.requested: None}
        else:
            for result in project[:FOCUS_FRAGMENTS]:
                chunk = result.payload
                focus.setdefault(chunk["source"], []).append(
                    (chunk["start_line"], chunk["end_line"]))
        python = {p: text for p, text in self._files.items() if p.endswith(".py")}
        scripts = [p for p in focus if p.lower().endswith(SCRIPT_EXTENSIONS)]
        focus = {p: lines for p, lines in focus.items() if p in python or p in scripts}
        if not focus:
            return []
        graphs = []
        if any(path in python for path in focus):
            graphs.append(DependencyGraph(python, self.root.name))
        if scripts:  # solo entonces: un proyecto puede tener miles de .json de datos
            configs = read_files(self.root, [], CONFIG_EXTENSIONS,
                                 before_each_file=self.before_each_file)
            graphs.append(TypeScriptGraph({**configs, **self._files}, self.root))
        definitions, notes = {}, []
        for path, lines in focus.items():
            graph = next(g for g in graphs if path in g.sources)
            for definition in graph.used_definitions(path, lines):
                definitions[definition.path, definition.start_line] = definition
            imports = graph.imports(path)
            notes += [f"{title}: {', '.join(names)}" for title, names in (
                ("Not in the project (external or not found)", imports.external),
                ("Not found in the project", imports.unresolved),
                ("Could be more than one module (not followed)", imports.ambiguous),
                ("Project files that are never read", imports.unread)) if names]
        # Primero lo que nombra la pregunta y lo que usa el fragmento más parecido a ella.
        asked = set(tokenize(question))
        best = set(tokenize(project[0].content))
        ordered = sorted(definitions.values(), key=lambda d: (
            asked.isdisjoint(tokenize(d.name)), best.isdisjoint(tokenize(d.name))))
        payloads = []
        if notes:  # delante de las firmas: es corta y evita que se invente de dónde sale algo
            languages = {_language(path) for path in focus}
            payloads.append({"source": f"importaciones de {', '.join(focus)}",
                             "content": "\n".join(dict.fromkeys(notes)), "content_type": "imports",
                             "language": languages.pop() if len(languages) == 1 else None})
        for d in ordered[:MAX_SIGNATURES]:
            if signature := d.signature():
                payloads.append({
                    "source": d.path, "content": signature, "start_line": d.start_line,
                    "end_line": d.end_line, "content_type": "signature", "body": d.body,
                    "language": _language(d.path),
                    "section": d.name, "signature_without": d.signature})
        self.notices += [f"{path} no se puede analizar{'' if path.endswith('.py') else ' entero'} "
                         "(errores de sintaxis o código demasiado anidado): sus dependencias "
                         "pueden estar incompletas."
                         for graph in graphs for path in sorted(graph.broken)]
        return [RetrievalResult(f"dependency:{i}", 0.0,
                                {**payload, "chunk_id": f"dependency:{i}", "origin": "project"})
                for i, payload in enumerate(payloads)]

    def _read_chunks(self) -> list[dict]:
        code, prose = CodeSplitter(), RecursiveTextSplitter()
        files = read_files(self.root, self.notices, SEARCHED_EXTENSIONS, self.file,
                           self.before_each_file)
        self._files = files
        asked = self.file.relative_to(self.root).as_posix() if self.file else None
        chunks: dict[str, dict] = {}
        for source, text in files.items():
            self.before_each_file()
            path = Path(source)
            suffix = path.suffix.lower()
            if text is None or (source.lower().endswith(".min.js") and source != asked):
                continue
            if suffix in SCRIPT_EXTENSIONS:
                _add(chunks, split(source, text))
                continue
            is_code = suffix == ".py"
            document = ExtractedDocument(
                document_id_from_source(f"project:{source}"), source,
                "code" if is_code else "documentation", text,
                "python" if is_code else None, DocumentMetadata(path.suffix.lower()))
            try:
                pieces = (code if is_code else prose).chunk(document)
            except RecursionError:  # código con expresiones anidadísimas
                pieces = prose.chunk(document)
            _add(chunks, [chunk_to_payload(chunk) for chunk in pieces])
        return list(chunks.values())


def _add(chunks: dict[str, dict], payloads: list[dict]) -> None:
    for whole in payloads:
        for payload in _fit(whole):
            chunks[payload["chunk_id"]] = {**payload, "origin": "project"}


def _language(path: str) -> str:
    return "python" if path.endswith(".py") else language_of(path)


def read_files(root: Path, notices: list[str], extensions: set[str], file: Path | None = None,
               before_each_file=lambda: None) -> dict[str, str | None]:
    """Los archivos del proyecto con esas extensiones, más el pedido: ruta relativa -> texto,
    o None si no se puede leer. Es la única puerta por la que se lee el proyecto."""
    paths = {p for p in _project_files(root, notices) if p.suffix.lower() in extensions
             and not _is_installed(root, p)}
    if file:
        paths.add(file)
    files: dict[str, str | None] = {}
    for path in sorted(paths):
        before_each_file()
        try:
            text = _read_text(root, path)
            files[path.resolve().relative_to(root).as_posix()] = text
        except UnreadableFile:
            # git sigue listando lo borrado sin registrar.
            if path.is_relative_to(root) and path.exists():
                files.setdefault(path.relative_to(root).as_posix(), None)
    return files


def _is_installed(root: Path, path: Path) -> bool:
    """Dependencias de JavaScript, que no se leen ni aunque git no las ignore."""
    return (path.suffix.lower() in {*SCRIPT_EXTENSIONS, *CONFIG_EXTENSIONS}
            and "node_modules" in path.relative_to(root).parts)


def resolve_file(root: Path, file: Path) -> Path:
    """El archivo indicado, comprobando que se puede leer."""
    inside = root / file  # si no está ahí, se toma desde la carpeta actual
    path = inside if inside.exists() else Path(file).absolute()
    _read_text(root, path)
    return path.resolve()


def _project_files(root: Path, notices: list[str]) -> list[Path]:
    """En git, los archivos versionados y los nuevos no ignorados; fuera, todo menos dependencias."""
    git = _git_program(root)
    try:
        files = _git_files(git, root, notices)
    except RuntimeError as exc:
        # Recorrer un repositorio a mano leería lo que git ignora.
        if any((folder / ".git").exists() for folder in (root, *root.parents)):
            raise RuntimeError(f"No se puede saber qué archivos ignora git en {root}. {exc}") from exc
        return _walk(git, root, notices)
    if not files and any(root.iterdir()):
        notices.append(f"Git no lista ningún archivo en {root}: puede que un repositorio superior "
                       "ignore esa carpeta.")
    return files


def _git_program(root: Path) -> str | None:
    """git según el PATH. Por su nombre, Windows ejecutaría antes el que traiga el proyecto."""
    name = "git.exe" if os.name == "nt" else "git"
    current = Path.cwd().resolve()
    for entry in os.get_exec_path():
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():
            continue
        program = folder / name
        if program.is_file() and os.access(program, os.X_OK):
            real = program.resolve()
            if real.parent != current and not real.is_relative_to(root):
                return str(program)
    return None


def _git_files(git: str | None, folder: Path, notices: list[str]) -> list[Path]:
    if not git:
        raise RuntimeError("No encuentro git en el PATH, o está dentro de la carpeta del proyecto y no se usa.")
    command = [git, "--no-pager", "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
               "-C", str(folder), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    env = {k: v for k, v in os.environ.items() if k not in GIT_REDIRECTIONS}
    listing = subprocess.run(command, capture_output=True, env={**env, **GIT_SAFETY})
    if listing.returncode:
        raise RuntimeError(listing.stderr.decode(errors="replace").strip())
    files = []
    for name in filter(None, listing.stdout.split(b"\0")):
        try:
            path = folder / os.fsdecode(name)
        except UnicodeDecodeError:
            notices.append(f"No leo {name.decode(errors='replace')}: su nombre no es UTF-8.")
            continue
        # Una carpeta en la lista es un submódulo u otro repositorio.
        files += _repository_files(git, path, notices) if path.is_dir() else [path]
    return files


def _repository_files(git: str | None, folder: Path, notices: list[str]) -> list[Path]:
    """Los archivos de un repositorio que está dentro del proyecto, según su propio git."""
    if _is_link(str(folder)) or not (folder / ".git").exists():
        return []
    try:
        return _git_files(git, folder, notices)
    except RuntimeError as exc:
        notices.append(f"No leo {folder}: no se puede saber qué ignora git. {exc}")
        return []


def _walk(git: str | None, root: Path, notices: list[str]) -> list[Path]:
    files = []
    for folder, dirs, names in os.walk(root):
        plain = []
        for d in dirs:
            path = os.path.join(folder, d)
            if (d.startswith(".") or d in IGNORED_DIRS or _is_link(path)
                    or any(os.path.exists(os.path.join(path, mark)) for mark in ENVIRONMENT_MARKS)):
                continue
            if os.path.exists(os.path.join(path, ".git")):
                files += _repository_files(git, Path(path), notices)
            else:
                plain.append(d)
        dirs[:] = plain
        files += [Path(folder, name) for name in names]
    return files


def _is_link(folder: str) -> bool:
    # os.walk entra en las junctions de Windows, que no cuentan como enlaces simbólicos.
    return os.path.normcase(os.path.realpath(folder)) != os.path.normcase(folder)


def _read_text(root: Path, path: Path) -> str:
    """El contenido del archivo, si se puede leer sin salir de la carpeta ni tocar secretos."""
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise UnreadableFile(f"{path} está fuera de la carpeta del proyecto {root}.")
        if not resolved.is_file():
            raise UnreadableFile(f"{path} no es un archivo.")
        # El nombre pedido y aquel al que lleve un enlace.
        if _is_secret(Path(path.name)) or _is_secret(resolved.relative_to(root)):
            raise UnreadableFile(f"{path} puede contener secretos y no se lee nunca.")
        with resolved.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise UnreadableFile(f"No se puede leer {path}: {exc.strerror or exc}") from exc
    if len(data) > MAX_FILE_BYTES:
        raise UnreadableFile(f"{path} pasa de {MAX_FILE_BYTES // 1000} KB y no se lee.")
    if b"\0" in data:
        raise UnreadableFile(f"{path} no es un archivo de texto.")
    text = data.decode("utf-8-sig", errors="replace")
    if _PRIVATE_KEY.search(text):
        raise UnreadableFile(f"{path} contiene una clave privada y no se lee nunca.")
    return text


def _is_secret(relative: Path) -> bool:
    *folders, name = [part.lower() for part in relative.parts]
    if not SECRET_DIRS.isdisjoint(folders) or name in SECRET_DIRS:
        return True
    if any(fnmatch(name, pattern) for pattern in SECRET_NAMES):
        return True
    if folders[-1:] == [".docker"] and name == "config.json":
        return True
    if name.lstrip(".").split(".")[0] in SECRET_WORDS:
        return True
    return os.path.splitext(name)[1] not in CODE_EXTENSIONS_WITH_ANY_NAME and (
        not SECRET_WORDS.isdisjoint(re.split(r"[^a-z]+", name)) or "credentials" in folders)


def _fit(payload: dict) -> list[dict]:
    """El fragmento, partido por líneas si es demasiado grande."""
    if len(payload["content"].encode()) <= MAX_CHUNK_BYTES:
        return [payload]
    pieces: list[tuple[int, int, str]] = []  # (primera línea, última, texto)
    for number, line in enumerate(payload["content"].splitlines(), start=payload["start_line"]):
        step = MAX_CHUNK_BYTES * len(line) // max(len(line.encode()), 1) or 1
        for start in range(0, len(line) or 1, step):
            part = line[start:start + step]
            if pieces and len(f"{pieces[-1][2]}\n{part}".encode()) <= MAX_CHUNK_BYTES:
                first, _, text = pieces[-1]
                pieces[-1] = (first, number, f"{text}\n{part}")
            else:
                pieces.append((number, number, part))
    return [{**payload, "chunk_id": f"{payload['chunk_id']}:{i}", "content": text,
             "start_line": first, "end_line": last}
            for i, (first, last, text) in enumerate(pieces)]


def _repeats(one: dict, other: dict) -> bool:
    """Si uno trae el texto del otro, como una clase el de sus métodos."""
    return (one["source"] == other["source"]
            and one["start_line"] <= other["end_line"] and other["start_line"] <= one["end_line"]
            and (one["content"] in other["content"] or other["content"] in one["content"]))
