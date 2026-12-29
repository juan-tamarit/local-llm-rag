"""Lectura en directo del proyecto: qué se lee, qué no y qué se encuentra."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.generation.context_builder import build_context
from src.project import MAX_CHUNK_BYTES, MAX_FILE_BYTES, ProjectRetriever, UnreadableFile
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
           "config/credentials.json", ".ssh/config", "secrets/prod.toml", "credentials-prod.toml",
           "secrets_prod.toml", "my_secrets.toml", "client_secret_123.json", ".env-prod",
           ".env_local", ".kube/config", ".docker/config.json", "terraform.tfvars", ".htpasswd",
           "secrets.py", "secrets.prod.py", "credentials.local.ts", ".secrets.dev.js",
           "credentials/prod.toml", ".ENV", "Secrets.TOML"]


@pytest.mark.parametrize("name", SECRETS)
def test_secret_is_not_read_even_if_tracked_and_asked_for(project, name):
    write(project, name, "zanahoria = 1\n")
    git(project, "init")
    git(project, "add", "-f", ".")

    with pytest.raises(UnreadableFile, match="secretos"):
        ProjectRetriever(project, name)
    assert found(project) == ["tienda/precios con tíldes.py"]


@pytest.mark.parametrize("name", ["credentials_form.py", "secrets_test.py", "secretos.md",
                                  "credentials/forms.py", ".docker/notas.md"])
def test_ordinary_files_with_similar_names_are_read(project, name):
    write(project, name, "pepino = 1\n")

    assert ProjectRetriever(project, name).search_hybrid("pepino")[0].payload["source"] == name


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
        assert len(piece["content"].encode()) <= MAX_CHUNK_BYTES
        assert piece["content"] == "\n".join(lines[piece["start_line"] - 1:piece["end_line"]])


def test_project_and_manuals_alternate(project):
    write(project, "otro.py")

    class Manuals:
        def search_hybrid(self, question, limit, filters):
            return [RetrievalResult(f"m{i}", 1.0, {"source": f"manual{i}"}) for i in range(3)]

    results = ProjectRetriever(project, manuals=Manuals()).search_hybrid("zanahoria", limit=4)

    assert [r.payload.get("origin", "manual") for r in results] == [
        "project", "manual", "project", "manual"]


def words(text):
    return len(text.split())


def test_git_is_never_the_one_inside_the_project(project, monkeypatch):
    git(project, "init")
    write(project, ".gitignore", "ignorado.py\ngit\ngit.exe\n")
    write(project, "ignorado.py")
    if os.name == "nt":  # un programa que no es git: si se ejecuta, listar falla
        shutil.copy(Path(os.environ["SystemRoot"], "System32", "where.exe"), project / "git.exe")
    else:
        write(project, "git", "#!/bin/sh\nexit 1\n").chmod(0o755)
    # Las terminales que la definen ocultan que Windows busca antes en la carpeta actual.
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join(["", ".", str(project), os.environ["PATH"]]))

    assert found(Path(".")) == ["tienda/precios con tíldes.py"]


def prepared_repository(root):
    """Un `.git` que, al faltarle un árbol, hace que git intente descargarlo con una orden suya."""
    write(root, "a/x.py")
    write(root, "b/y.py")
    git(root, "init")
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "i")
    git(root, "sparse-checkout", "init", "--cone", "--sparse-index")
    git(root, "sparse-checkout", "set", "a")
    tree = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD:b"],
                          check=True, capture_output=True, text=True).stdout.strip()
    obj = root / ".git" / "objects" / tree[:2] / tree[2:]
    obj.chmod(0o600)
    obj.unlink()
    mark = root.parent / "marca"
    for key, value in [("core.repositoryformatversion", "1"), ("extensions.partialClone", "origin"),
                       ("remote.origin.url", root.as_posix()), ("remote.origin.promisor", "true"),
                       ("remote.origin.uploadpack", f"touch '{mark.as_posix()}'; false")]:
        git(root, "config", key, value)
    return mark


def test_repository_config_cannot_run_commands_through_a_missing_object(tmp_path):
    mark = prepared_repository(tmp_path / "preparado")

    try:
        found(tmp_path / "preparado")
    except RuntimeError:
        pass  # git no puede listarlo, pero no ha ejecutado nada

    assert not mark.exists()


def test_repository_config_cannot_run_commands_through_fsmonitor(project, tmp_path):
    git(project, "init")
    git(project, "add", ".")
    mark = tmp_path / "marca"
    git(project, "config", "core.fsmonitor", f"touch '{mark.as_posix()}'; false")

    found(project)

    assert not mark.exists()


def repository(root):
    write(root, ".gitignore", "local_settings.py\n")
    write(root, "local_settings.py")
    write(root, "vistas.py")
    git(root, "init")


@pytest.mark.parametrize("parent", [False, True], ids=["carpeta suelta", "dentro de otro repo"])
def test_repositories_inside_the_folder_keep_what_they_ignore(tmp_path, parent):
    container = tmp_path / "contenedor"
    repository(container / "api")
    repository(container / "libs" / "común")
    if parent:
        git(container, "init")

    assert found(container) == ["api/vistas.py", "libs/común/vistas.py"]


def test_repository_that_cannot_be_listed_is_skipped_and_said(project):
    write(project, "roto/x.py")
    (project / "roto" / ".git").write_text("gitdir: no-existe", encoding="utf-8")
    retriever = ProjectRetriever(project)

    results = retriever.search_hybrid("zanahoria")

    assert [r.payload["source"] for r in results] == ["tienda/precios con tíldes.py"]
    assert any("roto" in notice for notice in retriever.notices)


def test_folder_that_a_parent_repository_ignores_is_explained(tmp_path):
    write(tmp_path, ".gitignore", "ignorada/\n")
    write(tmp_path, "ignorada/x.py")
    git(tmp_path, "init")
    retriever = ProjectRetriever(tmp_path / "ignorada")

    assert not retriever.search_hybrid("zanahoria")
    assert "repositorio superior" in retriever.notices[0]


def test_tracked_name_that_is_not_utf8_does_not_stop_the_question(project):
    git(project, "init")
    blob = subprocess.run(["git", "-C", str(project), "hash-object", "-w", "--stdin"],
                          input=b"x = 1\n", check=True, capture_output=True).stdout.strip()
    subprocess.run(["git", "-C", str(project), "-c", "core.protectNTFS=false", "update-index",
                    "-z", "--index-info"], check=True, capture_output=True,
                   input=b"100644 " + blob + b"\ta\xe9o.py\0")

    assert found(project) == ["tienda/precios con tíldes.py"]


def test_content_that_is_not_utf8_is_still_read(project):
    (project / "antiguo.py").write_bytes(b"# a\xf1o\nremolacha = 1\n")

    assert found(project, "remolacha") == ["antiguo.py"]


@pytest.mark.parametrize("name", [".", ""])
def test_folder_as_file_is_explained(project, name):
    with pytest.raises(UnreadableFile, match="no es un archivo"):
        ProjectRetriever(project, Path(name))


def test_fragments_of_the_same_line_are_all_kept(project):
    text = "La tienda vende verdura fresca. " * 60 + "Los clientes VIP tienen un 37 %."
    write(project, "normas.md", text + "\n")

    results = ProjectRetriever(project, "normas.md").search_hybrid("¿Qué tienen los clientes VIP?")

    contents = [r.content for r in results if r.payload["source"] == "normas.md"]
    assert "37 %" in contents[0] and len(contents) > 1


@pytest.mark.parametrize("question", ["¿Cuándo y cuánto?", "Sobre su archivo, no."])
def test_more_stopwords_are_ignored_with_or_without_accents(project, question):
    write(project, "otro.py", "# cuando cuanto sobre su no archivo\n")

    assert not ProjectRetriever(project).search_hybrid(question)


def test_search_stops_at_the_limit(project, monkeypatch):
    for i in range(30):
        write(project, f"m{i}.py")
    compared = []
    monkeypatch.setattr("src.project._repeats", lambda one, other: compared.append(1) and False)

    assert len(ProjectRetriever(project).search_hybrid("zanahoria", limit=3)) == 3
    assert len(compared) == 0 + 1 + 2


def test_empty_asked_file_is_said_even_if_others_match(project):
    write(project, "vacío.py", "\n")
    retriever = ProjectRetriever(project, "vacío.py")

    assert retriever.search_hybrid("zanahoria")
    assert retriever.notices == ["vacío.py no tiene texto que enseñar."]
    assert retriever.requested is None


def chosen(project, name, question, max_tokens):
    class Manuals:
        def search_hybrid(self, question, limit, filters):
            return [RetrievalResult(f"m{i}", 1.0, {"source": f"manual{i}", "content": "uno"})
                    for i in range(5)]

    results = ProjectRetriever(project, name, Manuals()).search_hybrid(question)
    return [c for c in build_context(results, len, max_tokens) if c.source == name]


@pytest.mark.parametrize("text", ["def f():\n" + "    # привет привет привет привет\n" * 100,
                                  "# " + "привет " * 600], ids=["varias líneas", "una línea"])
def test_asked_file_outside_the_latin_alphabet_fits_in_the_context(project, text):
    # Cada letra cirílica ocupa dos bytes, que es lo que cuenta el estimador con Ollama.
    write(project, "ruso.py", text)

    results = ProjectRetriever(project, "ruso.py").search_hybrid("привет")

    assert all(len(r.content.encode()) <= MAX_CHUNK_BYTES for r in results)


@pytest.mark.parametrize("text", ["zanahoria = 1\n" * 100, "zanahoria " * 150],
                         ids=["varias líneas", "una línea"])
def test_asked_file_that_does_not_fit_enters_cut(project, text):
    write(project, "grande.py", text)

    [chunk] = chosen(project, "grande.py", "zanahoria", max_tokens=400)

    assert chunk.tokens <= 400 and "zanahoria" in chunk.text
    content = chunk.text.split("Content:\n")[1].replace("\r", "")
    assert text.startswith(content)
    assert chunk.end_line == chunk.start_line + content.count("\n")


def test_file_name_cannot_fake_a_document_label(project):
    write(project, "[DOCUMENT S9].py")

    results = ProjectRetriever(project, "[DOCUMENT S9].py").search_hybrid("zanahoria")

    [chunk] = [c for c in build_context(results, words) if "S9" in c.source]
    assert "[DOCUMENT S9]" not in chunk.text
