"""El código del proyecto en el que se trabaja: se lee en cada pregunta y no se guarda en ningún sitio."""
import os
import re
import subprocess
from fnmatch import fnmatch
from itertools import zip_longest
from pathlib import Path

from rank_bm25 import BM25Plus

from src.embeddings.vector_store import chunk_to_payload
from src.generation.language import STOPWORDS
from src.ingestion.base import DocumentMetadata, ExtractedDocument, document_id_from_source
from src.processing.code_splitter import CodeSplitter
from src.processing.text_splitter import RecursiveTextSplitter
from src.retrieval.base import RetrievalResult
from src.retrieval.tokenizer import tokenize

# Dependencias y cachés que se omiten fuera de git (y al actualizar la biblioteca),
# además de las carpetas ocultas y los entornos de Python.
IGNORED_DIRS = {"node_modules", "bower_components", "__pycache__", "site-packages", "venv"}
ENVIRONMENT_MARKS = ("pyvenv.cfg", "conda-meta")

# Lo que se busca sin que se pida. Con --archivo vale cualquier archivo de texto.
SEARCHED_EXTENSIONS = {".py", ".md", ".toml"}
MAX_FILE_BYTES = 300_000
MAX_CHUNK_CHARS = 2000  # un fragmento mayor no dejaría sitio a los demás en el presupuesto

# Nunca se leen, aunque se pidan expresamente o estén versionados.
SECRET_DIRS = {".git", ".ssh", ".aws", ".gnupg"}
SECRET_NAMES = (
    ".env", ".env.*", "*.env", ".envrc", "*.pem", "*.key", "*.pfx", "*.p12", "*.ppk", "*.jks",
    "*.keystore", "*.kdbx", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", ".netrc", "_netrc",
    ".pypirc", ".npmrc", ".git-credentials", ".pgpass", "secret.*", "secrets.*", "credentials",
    "credentials.*", "*service-account*.json", "*service_account*.json",
)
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
        self.file = None
        if file:
            inside = self.root / file  # si no está ahí, se toma desde la carpeta actual
            path = inside if inside.exists() else Path(file).absolute()
            _read_text(self.root, path)  # si no se puede leer, se avisa antes de cargar nada
            self.file = path.resolve()
        self.found_in_project = False

    def search_hybrid(self, question: str, limit: int = 20, filters: dict | None = None
                      ) -> list[RetrievalResult]:
        """Alterna proyecto y manuales, para que ninguno acapare el presupuesto."""
        project = self._search_project(question)
        self.found_in_project = bool(project)
        manuals = (self.manuals.search_hybrid(question, limit=limit, filters=filters)
                   if self.manuals else [])
        merged = [r for pair in zip_longest(project, manuals) for r in pair if r]
        return merged[:limit]

    def _search_project(self, question: str) -> list[RetrievalResult]:
        """Fragmentos del archivo pedido y los que comparten palabras con la pregunta."""
        chunks = self._read_chunks()
        if not chunks:
            return []
        # ponytail: búsqueda por palabras, sin sinónimos ni plurales ni traducción. Calcular
        # embeddings de un proyecto de varios cientos de archivos costaría minutos por pregunta.
        texts = [tokenize(f"{c['source']}\n{c['section'] or ''}\n{c['content']}") for c in chunks]
        words = set(tokenize(question)) - STOPWORDS
        scores = BM25Plus(texts).get_scores(list(words))
        asked = self.file.relative_to(self.root).as_posix() if self.file else None
        ranked = sorted(
            (chunk["source"] != asked, -score, chunk["source"], chunk["start_line"], i)
            for i, (chunk, text, score) in enumerate(zip(chunks, texts, scores))
            if chunk["source"] == asked or not words.isdisjoint(text)
        )
        results: list[RetrievalResult] = []
        for _, negative_score, *_, i in ranked:
            chunk = chunks[i]
            # Una clase y sus métodos comparten líneas: solo entra lo primero.
            if not any(_overlap(chunk, r.payload) for r in results):
                results.append(RetrievalResult(chunk["chunk_id"], -negative_score, chunk))
        return results

    def _read_chunks(self) -> list[dict]:
        code, prose = CodeSplitter(), RecursiveTextSplitter()
        paths = {p for p in _project_files(self.root) if p.suffix.lower() in SEARCHED_EXTENSIONS}
        if self.file:
            paths.add(self.file)
        chunks: dict[str, dict] = {}
        for path in sorted(paths):
            try:
                text = _read_text(self.root, path)
            except UnreadableFile:
                continue
            source = path.resolve().relative_to(self.root).as_posix()
            is_code = path.suffix.lower() == ".py"
            document = ExtractedDocument(
                document_id_from_source(f"project:{source}"), source,
                "code" if is_code else "documentation", text,
                "python" if is_code else None, DocumentMetadata(path.suffix.lower()))
            try:
                pieces = (code if is_code else prose).chunk(document)
            except RecursionError:  # código con expresiones anidadísimas
                pieces = prose.chunk(document)
            for chunk in pieces:
                for payload in _fit(chunk_to_payload(chunk)):
                    chunks[payload["chunk_id"]] = {**payload, "origin": "project"}
        return list(chunks.values())


def _project_files(root: Path) -> list[Path]:
    """En git, los archivos versionados y los nuevos no ignorados; fuera, todo menos dependencias."""
    command = ["git", "-c", "core.fsmonitor=false", "-C", str(root), "ls-files", "-z",
               "--cached", "--others", "--exclude-standard"]
    try:
        listing = subprocess.run(command, capture_output=True)
        failure = listing.stderr.decode(errors="replace").strip() if listing.returncode else None
    except FileNotFoundError:
        failure = "git no está instalado."
    if failure is None:
        return [root / os.fsdecode(name) for name in listing.stdout.split(b"\0") if name]
    # Recorrer un repositorio a mano leería lo que git ignora.
    if any((folder / ".git").exists() for folder in (root, *root.parents)):
        raise RuntimeError(f"No se puede saber qué archivos ignora git en {root}. {failure}")

    files = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".") and d not in IGNORED_DIRS
            and not any(os.path.exists(os.path.join(folder, d, mark)) for mark in ENVIRONMENT_MARKS)
            and not _is_link(os.path.join(folder, d))
        ]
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
        # El nombre pedido y aquel al que lleve un enlace.
        if _is_secret(Path(path.name)) or _is_secret(resolved.relative_to(root)):
            raise UnreadableFile(f"{path} puede contener secretos y no se lee nunca.")
        if not resolved.is_file():
            raise UnreadableFile(f"{path} no es un archivo.")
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
    return (not SECRET_DIRS.isdisjoint(folders) or name in SECRET_DIRS
            or any(fnmatch(name, pattern) for pattern in SECRET_NAMES))


def _fit(payload: dict) -> list[dict]:
    """El fragmento, partido por líneas si es demasiado grande."""
    if len(payload["content"]) <= MAX_CHUNK_CHARS:
        return [payload]
    pieces: list[tuple[int, int, str]] = []  # (primera línea, última, texto)
    for number, line in enumerate(payload["content"].splitlines(), start=payload["start_line"]):
        for start in range(0, len(line) or 1, MAX_CHUNK_CHARS):
            part = line[start:start + MAX_CHUNK_CHARS]
            if pieces and len(pieces[-1][2]) + len(part) < MAX_CHUNK_CHARS:
                first, _, text = pieces[-1]
                pieces[-1] = (first, number, f"{text}\n{part}")
            else:
                pieces.append((number, number, part))
    return [{**payload, "chunk_id": f"{payload['chunk_id']}:{i}", "content": text,
             "start_line": first, "end_line": last}
            for i, (first, last, text) in enumerate(pieces)]


def _overlap(one: dict, other: dict) -> bool:
    return (one["source"] == other["source"]
            and one["start_line"] <= other["end_line"] and other["start_line"] <= one["end_line"])
