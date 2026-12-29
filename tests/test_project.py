"""Lectura en directo del proyecto: qué se lee, qué no y qué se encuentra."""
import os
import subprocess

import pytest

from src.project import MAX_CHUNK_CHARS, MAX_FILE_BYTES, ProjectRetriever, UnreadableFile
from src.retrieval.base import RetrievalResult

DISCOUNT = "def calcular_descuento(precio):\n    return precio * 0.9  # zanahoria\n"


def write(root, name, text=DISCOUNT):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def found(root, question="zanahoria", **options):
    return [r.payload["source"] for r in ProjectRetriever(root, **options).search_hybrid(question)]


def link_folder(link, target):
    if os.name == "nt":  # una junction no pide permisos de administrador
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "mi proyécto"
    write(root, "tienda/precios con tíldes.py")
    return root


def test_fragment_has_path_and_lines(project):
    [result] = ProjectRetriever(project).search_hybrid("¿Qué hace calcular_descuento?")

    assert result.payload["source"] == "tienda/precios con tíldes.py"
    assert (result.payload["start_line"], result.payload["end_line"]) == (1, 2)
    assert result.payload["origin"] == "project"


def test_saved_change_is_seen_by_the_next_question(project):
    retriever = ProjectRetriever(project)
    assert not retriever.search_hybrid("remolacha")

    write(project, "nuevo.py", "REMOLACHA = 1\n")

    assert [r.payload["source"] for r in retriever.search_hybrid("remolacha")] == ["nuevo.py"]


def test_stopwords_alone_do_not_match(project):
    write(project, "otro.py", "# de la que se usa\n")

    assert found(project, "¿de la zanahoria?") == ["tienda/precios con tíldes.py"]


def test_class_and_its_methods_are_not_repeated(project):
    write(project, "clase.py", "class Cesta:\n    def total(self):\n        return 'pepino'\n")

    assert found(project, "pepino") == ["clase.py"]


def test_git_reads_tracked_and_new_files_but_not_ignored_ones(project):
    git(project, "init")
    write(project, ".gitignore", "ignorado.py\n")
    write(project, "ignorado.py")
    git(project, "add", "tienda")
    write(project, "nuevo.py")

    assert found(project) == ["nuevo.py", "tienda/precios con tíldes.py"]
    assert found(project / "tienda") == ["precios con tíldes.py"]


def test_repository_that_git_cannot_list_is_not_walked(project):
    (project / ".git").write_text("gitdir: no-existe", encoding="utf-8")

    with pytest.raises(RuntimeError, match="ignora git"):
        found(project)


def test_without_git_environments_dependencies_and_caches_are_skipped(project):
    for name in (".venv/a.py", "node_modules/b.py", "__pycache__/c.py", "entorno/d.py"):
        write(project, name)
    write(project, "entorno/pyvenv.cfg", "")

    assert found(project) == ["tienda/precios con tíldes.py"]


SECRETS = [".env", ".env.local", "prod.env", "clave.pem", "server.key", "id_rsa", "secrets.toml",
           "config/credentials.json", ".ssh/config"]


@pytest.mark.parametrize("name", SECRETS)
def test_secret_is_not_read_even_if_tracked_and_asked_for(project, name):
    write(project, name, "zanahoria = 1\n")
    git(project, "init")
    git(project, "add", "-f", ".")

    with pytest.raises(UnreadableFile, match="secretos"):
        ProjectRetriever(project, name)
    assert found(project) == ["tienda/precios con tíldes.py"]


def test_secret_with_searched_extension_is_not_searched(project):
    write(project, "secrets.py", "zanahoria = 1\n")

    assert found(project) == ["tienda/precios con tíldes.py"]


def test_private_key_is_not_read_whatever_its_name(project):
    write(project, "notas.md", "zanahoria\n-----BEGIN OPENSSH PRIVATE KEY-----\n")

    assert found(project) == ["tienda/precios con tíldes.py"]


@pytest.mark.parametrize("content, reason", [
    ("zanahoria\0", "texto"), ("zanahoria " * (MAX_FILE_BYTES // 10 + 1), "KB"),
], ids=["binario", "enorme"])
def test_binary_and_huge_files_are_skipped(project, content, reason):
    write(project, "raro.py", content)

    assert found(project) == ["tienda/precios con tíldes.py"]
    with pytest.raises(UnreadableFile, match=reason):
        ProjectRetriever(project, "raro.py")


@pytest.mark.parametrize("repository", [False, True], ids=["sin git", "con git"])
def test_linked_folder_that_leaves_the_project_is_not_read(project, tmp_path, repository):
    write(tmp_path / "fuera", "ajeno.py")
    link_folder(project / "enlace", tmp_path / "fuera")
    if repository:
        git(project, "init")

    assert found(project) == ["tienda/precios con tíldes.py"]
    with pytest.raises(UnreadableFile, match="fuera"):
        ProjectRetriever(project, "enlace/ajeno.py")


def test_symlinked_file_to_outside_or_to_a_secret_is_not_read(project, tmp_path):
    write(tmp_path, "ajeno.py")
    write(project, ".env")
    try:
        (project / "a.py").symlink_to(tmp_path / "ajeno.py")
    except OSError:
        pytest.skip("Windows sin permiso para crear enlaces simbólicos")
    (project / "b.py").symlink_to(project / ".env")

    assert found(project) == ["tienda/precios con tíldes.py"]


def test_link_inside_the_project_to_a_secret_folder_is_not_read(project):
    write(project, ".ssh/config", "zanahoria\n")
    link_folder(project / "claves", project / ".ssh")

    with pytest.raises(UnreadableFile, match="secretos"):
        ProjectRetriever(project, "claves/config")


def test_file_outside_the_project_is_rejected(project, tmp_path):
    outside = write(tmp_path, "ajeno.py")

    with pytest.raises(UnreadableFile, match="fuera"):
        ProjectRetriever(project, outside)


def test_missing_file_and_missing_folder_are_explained(project):
    with pytest.raises(UnreadableFile, match="No se puede leer"):
        ProjectRetriever(project, "no-está.py")
    with pytest.raises(ValueError, match="No es una carpeta"):
        ProjectRetriever(project / "no-está")


def test_asked_file_comes_first_even_without_matching_words(project):
    write(project, "estilo.css", "body { color: red }\n")

    assert found(project, file="estilo.css") == ["estilo.css", "tienda/precios con tíldes.py"]
    assert found(project, "¿Qué hace?", file="estilo.css") == ["estilo.css"]


def test_huge_function_is_split_keeping_line_numbers(project):
    body = "".join(f"    valor_{i} = 'relleno relleno relleno'\n" for i in range(200))
    path = write(project, "larga.py", f"def larga():\n{body}    zanahoria = 1\n")
    lines = path.read_text(encoding="utf-8").splitlines()

    results = ProjectRetriever(project, "larga.py").search_hybrid("zanahoria")

    pieces = [r.payload for r in results if r.payload["source"] == "larga.py"]
    assert len(pieces) > 1 and pieces[0]["end_line"] == len(lines)
    for piece in pieces:
        assert len(piece["content"]) <= MAX_CHUNK_CHARS
        assert piece["content"] == "\n".join(lines[piece["start_line"] - 1:piece["end_line"]])


def test_project_and_manuals_alternate(project):
    write(project, "otro.py")

    class Manuals:
        def search_hybrid(self, question, limit, filters):
            return [RetrievalResult(f"m{i}", 1.0, {"source": f"manual{i}"}) for i in range(3)]

    results = ProjectRetriever(project, manuals=Manuals()).search_hybrid("zanahoria", limit=4)

    assert [r.payload.get("origin", "manual") for r in results] == [
        "project", "manual", "project", "manual"]
