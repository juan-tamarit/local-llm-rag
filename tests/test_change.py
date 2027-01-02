"""La orden `cambiar`: proyectos en carpetas temporales y generador simulado."""
import io
import os
import stat
import subprocess
import sys

import pytest

from src import change, change_cli
from src.generation.base import GenerationConfig

CODE = b"def media(valores):\n    return sum(valores) / len(valores)\n"


def edit(old: str, new: str) -> str:
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


GUARD = edit("    return sum(valores) / len(valores)",
             "    return sum(valores) / len(valores) if valores else 0")
GUARDED = b"def media(valores):\n    return sum(valores) / len(valores) if valores else 0\n"


class FakeLLM:
    def __init__(self, answer, truncated=False, during=None):
        self.answer, self.cut, self.during = answer, truncated, during
        self.truncated = False
        self.messages = None

    def generate_stream(self, messages, max_new_tokens):
        self.messages = messages
        if self.during:
            self.during()
        yield from self.answer.splitlines(keepends=True)
        self.truncated = self.cut


class WordCounter:
    def count(self, text):
        return len(text.split())

    def count_messages(self, messages):
        return sum(self.count(m["content"]) for m in messages)


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "proyecto"
    folder.mkdir()
    (folder / "media.py").write_bytes(CODE)
    return folder


@pytest.fixture
def run(project, monkeypatch, capsys):
    """Ejecuta `cambiar` y devuelve (código de salida, salida, errores)."""
    def run(answer=GUARD, reply="s", file="media.py", llm=None, terminal=True,
            config=GenerationConfig(), root=project):
        llm = llm or FakeLLM(answer)
        monkeypatch.setattr("src.generation.engine.load_generator",
                            lambda: (llm, WordCounter(), config))
        monkeypatch.setattr(sys, "stdin", Terminal() if terminal else io.StringIO("s\n"))
        monkeypatch.setattr(change_cli, "_can_confirm", lambda: terminal)

        def ask(prompt):
            print(prompt)
            if isinstance(reply, BaseException):
                raise reply
            return reply() if callable(reply) else reply

        monkeypatch.setattr("builtins.input", ask)
        code = 0
        try:
            change_cli.main([str(file), "no dividas entre cero", "--proyecto", str(root)])
        except SystemExit as exc:
            code = exc.code
        captured = capsys.readouterr()
        errors = captured.err + (code if isinstance(code, str) else "")
        return code, captured.out, errors

    return run


def leftovers(folder):
    return sorted(p.name for p in folder.iterdir())


def test_shows_the_diff_before_writing_and_applies_on_yes(project, run):
    seen = []

    def reply():
        seen.append((project / "media.py").read_bytes())
        return " Sí "

    code, out, _ = run(reply=reply)

    assert code == 0 and seen == [CODE]
    assert "-    return sum(valores) / len(valores)\n" in out
    assert "+    return sum(valores) / len(valores) if valores else 0\n" in out
    assert out.index("+    return") < out.index("¿Aplicar")
    assert (project / "media.py").read_bytes() == GUARDED
    assert leftovers(project) == ["media.py"]


@pytest.mark.parametrize("reply", ["", "n", "no", "y", "ss", EOFError(), KeyboardInterrupt()])
def test_writes_nothing_without_an_explicit_yes(project, run, reply):
    code, _, errors = run(reply=reply)

    assert code and (project / "media.py").read_bytes() == CODE
    assert "Traceback" not in errors


def test_never_applies_without_a_terminal(project, run):
    code, out, errors = run(terminal=False)

    assert code and "+    return" in out and "terminal" in errors
    assert "¿Aplicar" not in out
    assert (project / "media.py").read_bytes() == CODE


def test_confirmation_needs_a_terminal_for_input_and_output(monkeypatch):
    for stdin, stdout, expected in ((Terminal(), Terminal(), True), (io.StringIO(), Terminal(), False),
                                    (Terminal(), io.StringIO(), False), (None, Terminal(), False)):
        monkeypatch.setattr(sys, "stdin", stdin)
        monkeypatch.setattr(sys, "stdout", stdout)
        assert change_cli._can_confirm() is expected


@pytest.mark.parametrize("answer, reason", [
    (edit("    return 0", "    return 1"), "no está"),
    (edit("return sum(valores)", "return 0"), "no está"),  # un trozo de línea no vale
    (edit("    return sum(valores) / len(valores)", "    return sum(valores) / len(valores)"),
     "no cambia nada"),
    ("Claro, aquí tienes el cambio.", "formato"),
    ("<<<<<<< SEARCH\n    return 1\n=======\n    return 2", "formato"),
    ("<<<<<<< SEARCH\n    return 1\n>>>>>>> REPLACE", "formato"),
    (GUARD + "\n" + GUARD, "formato"),
    (edit("", "x = 1"), "formato"),
    (edit("    return 1", "    a\n=======\n    b"), "formato"),
    ("", "formato"),
])
def test_refuses_proposals_that_do_not_fit(project, run, answer, reason):
    code, out, errors = run(answer=answer)

    assert code and reason in errors and "¿Aplicar" not in out
    assert (project / "media.py").read_bytes() == CODE


def test_refuses_a_fragment_that_appears_twice(project, run):
    (project / "media.py").write_bytes(b"x = 1\nx = 1\n")

    code, _, errors = run(answer=edit("x = 1", "x = 2"))

    assert code and "2 veces" in errors
    assert (project / "media.py").read_bytes() == b"x = 1\nx = 1\n"


def test_never_applies_a_cut_answer(project, run):
    code, out, errors = run(llm=FakeLLM(GUARD, truncated=True))

    assert code and "cortó" in errors and "¿Aplicar" not in out
    assert (project / "media.py").read_bytes() == CODE


@pytest.mark.parametrize("moment", ["while generating", "while confirming"])
def test_refuses_if_the_file_changed_meanwhile(project, run, moment):
    def change_file():
        (project / "media.py").write_bytes(CODE + b"# otro\n")
        return "s"

    if moment == "while generating":
        code, _, errors = run(llm=FakeLLM(GUARD, during=change_file))
    else:
        code, _, errors = run(reply=change_file)

    assert code and "ha cambiado" in errors
    assert (project / "media.py").read_bytes() == CODE + b"# otro\n"
    assert leftovers(project) == ["media.py"]


@pytest.mark.parametrize("before, after", [
    (b"a = 1\r\nb = 2\r\n", b"a = 1\r\nb = 3\r\n"),
    (b"a = 1\nb = 2", b"a = 1\nb = 3"),
    (b"a = 1\rb = 2\r", b"a = 1\rb = 3\r"),
    (b"\xef\xbb\xbfa = 1\r\nb = 2\n# \xc3\xb1\x0c \r\n", b"\xef\xbb\xbfa = 1\r\nb = 3\n# \xc3\xb1\x0c \r\n"),
])
def test_keeps_encoding_and_line_endings_byte_by_byte(project, run, before, after):
    (project / "media.py").write_bytes(before)

    code, _, errors = run(answer=edit("b = 2", "b = 3"))

    assert code == 0, errors
    assert (project / "media.py").read_bytes() == after


def test_added_and_removed_lines_follow_the_neighbouring_line_ending():
    data = b"a\r\nb\nc"

    assert change.apply_edit(data, ["a"], ["a", "x"]) == b"a\r\nx\r\nb\nc"
    assert change.apply_edit(data, ["c"], ["c", "d"]) == b"a\r\nb\nc\nd"
    assert change.apply_edit(data, ["b", "c"], ["b"]) == b"a\r\nb"
    assert change.apply_edit(data, ["b"], []) == b"a\r\nc"


@pytest.mark.parametrize("data, expected", [(b"uno\r\ndos\n", b"uno\r\n"),
                                            (b"uno\ndos\r\n", b"uno\n"),
                                            (b"uno\r\ndos", b"uno")])
def test_removing_the_last_line_keeps_the_previous_ending(data, expected):
    assert change.apply_edit(data, ["dos"], []) == expected


@pytest.mark.parametrize("data", [b"a = '\xf1'\n", "a = 1\n".encode("utf-16"),
                                  b"# -*- coding: latin-1 -*-\na = 1\n"])
def test_refuses_encodings_it_cannot_keep(project, run, data):
    (project / "media.py").write_bytes(data)

    code, _, errors = run(answer=edit("a = 1", "a = 2"))

    assert code and ("UTF-8" in errors or "archivo de texto" in errors)
    assert (project / "media.py").read_bytes() == data


@pytest.mark.parametrize("before, note", [(CODE, "quedaría con un error"),
                                          (b"x = (\n" + CODE, "ya tenía un error")])
def test_warns_about_syntax_errors_before_asking(project, run, before, note):
    (project / "media.py").write_bytes(before)
    broken = edit("    return sum(valores) / len(valores)", "    return (")

    code, out, _ = run(answer=broken, reply="n")

    assert code and note in out and out.index(note) < out.index("¿Aplicar")
    assert (project / "media.py").read_bytes() == before


def test_compiling_does_not_run_the_code(project, run, tmp_path):
    mark = tmp_path / "ejecutado"

    run(answer=edit("def media(valores):", f"open({str(mark)!r}, 'w')\ndef media(valores):"))

    assert not mark.exists()


def test_hidden_characters_are_shown_and_not_sent_to_the_terminal(project, run):
    hostile = "    return 0  # \x1b[2K\r\u202e\u200b\u2028\ufe0f\x07\t "
    hostile = hostile.replace("\r", "\x1b[1A")

    code, out, errors = run(answer=edit("    return sum(valores) / len(valores)", hostile),
                            reply="n")

    assert code
    for character in "\x1b\u202e\u200b\u2028\ufe0f\x07\r":
        assert character not in out + errors
    for shown in ("⟨U+001B⟩", "⟨U+202E⟩", "⟨U+200B⟩", "⟨U+2028⟩", "⟨U+FE0F⟩", "⇥", "·\n"):
        assert shown in out


def test_the_refused_answer_is_shown_without_control_characters(project, run):
    _, out, errors = run(answer="\x1b[2JAplicado")

    assert "\x1b" not in out + errors and "⟨U+001B⟩" in errors


@pytest.mark.parametrize("file", ["../fuera.py", ".env", ".git/config", "secrets/a.py",
                                  "media.py:flujo", "media.py::$DATA", "no-existe.py", "."])
def test_never_touches_what_is_outside_or_secret(project, run, tmp_path, file):
    for path in ("../fuera.py", ".env", ".git/config", "secrets/a.py"):
        (project / path).parent.mkdir(exist_ok=True)
        (project / path).write_bytes(CODE)
    llm = FakeLLM(GUARD)

    code, _, errors = run(file=file, llm=llm)

    assert code and errors and llm.messages is None
    for path in ("../fuera.py", ".env", ".git/config", "secrets/a.py", "media.py"):
        assert (project / path).read_bytes() == CODE


@pytest.mark.parametrize("folder, name", [("secrets", "prod.py"), (".ssh", "config"),
                                          ("Secrets/dentro", "a.py"), (".docker", "config.json")])
def test_never_writes_in_a_secret_folder_even_from_inside_it(project, run, tmp_path, folder, name):
    inside = tmp_path / folder
    inside.mkdir(parents=True)
    (inside / name).write_bytes(CODE)
    llm = FakeLLM(GUARD)

    code, _, errors = run(file=name, llm=llm, root=inside)

    assert code and "carpeta de secretos" in errors and llm.messages is None
    assert (inside / name).read_bytes() == CODE


def test_a_file_that_is_not_code_is_secret_inside_credentials(run, tmp_path):
    inside = tmp_path / "Credentials" / "dentro"
    inside.mkdir(parents=True)
    (inside / "prod.yaml").write_bytes(CODE)
    llm = FakeLLM(GUARD)

    code, _, errors = run(file="prod.yaml", llm=llm, root=inside)

    assert code and "carpeta de secretos" in errors and llm.messages is None
    assert (inside / "prod.yaml").read_bytes() == CODE


def test_secret_words_in_folders_outside_the_project_do_not_block(run, tmp_path):
    inside = tmp_path / "password-manager" / "credentials" / ".docker"
    inside.mkdir(parents=True)
    (inside / "media.py").write_bytes(CODE)

    code, _, errors = run(root=inside)

    assert code == 0, errors
    assert (inside / "media.py").read_bytes() == GUARDED


def link_folder(link, target):
    """Una junction en Windows, que no pide permisos; en el resto, un enlace simbólico."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                       check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_refuses_paths_through_a_link(project, run, tmp_path, where):
    target = project / "real" if where == "inside" else tmp_path / "ajena"
    target.mkdir()
    (target / "media.py").write_bytes(CODE)
    link_folder(project / "atajo", target)

    code, _, errors = run(file="atajo/media.py")

    assert code and ("enlace" in errors or "fuera" in errors)
    assert (target / "media.py").read_bytes() == CODE


def test_refuses_if_the_folder_becomes_a_link_before_writing(project, run, tmp_path):
    (project / "pkg").mkdir()
    (project / "pkg" / "media.py").write_bytes(CODE)
    outside = tmp_path / "ajena"
    outside.mkdir()
    (outside / "media.py").write_bytes(CODE)

    def swap():
        (project / "pkg").rename(project / "antes")
        link_folder(project / "pkg", outside)
        return "s"

    code, _, errors = run(file="pkg/media.py", reply=swap)

    assert code and errors
    assert (outside / "media.py").read_bytes() == CODE and leftovers(outside) == ["media.py"]


def test_refuses_hard_links_and_read_only_files(project, run, tmp_path):
    os.link(project / "media.py", tmp_path / "otro_nombre.py")
    code, _, errors = run()
    assert code and "enlace duro" in errors
    (tmp_path / "otro_nombre.py").unlink()

    (project / "media.py").chmod(stat.S_IREAD)
    try:
        code, _, errors = run()
    finally:
        (project / "media.py").chmod(stat.S_IREAD | stat.S_IWRITE)
    assert code and "solo lectura" in errors
    assert (project / "media.py").read_bytes() == CODE


@pytest.mark.parametrize("network", [r"\\servidor\recurso", "//servidor/recurso",
                                     r"\/servidor/recurso", r"/\servidor\recurso"])
@pytest.mark.parametrize("which", ["root", "file"])
def test_refuses_network_paths_without_touching_them(tmp_path, monkeypatch, network, which):
    root = change.Path(network) if which == "root" else tmp_path
    file = change.Path("a.py") if which == "root" else change.Path(network, "a.py")

    def touched(*args, **kwargs):
        raise AssertionError("se ha tocado el disco antes de negarse")

    with monkeypatch.context() as patch:
        for owner, name in ((os, "stat"), (os, "lstat"), (os.path, "realpath"),
                            (change.Path, "exists"), (change.Path, "is_dir"),
                            (change.Path, "resolve")):
            patch.setattr(owner, name, touched)
        with pytest.raises(change.CannotApply, match="de red"):
            change.check_target(root, file)
        with pytest.raises(SystemExit, match="de red"):
            change_cli.main([str(file), "cambia", "--proyecto", str(root)])


@pytest.mark.parametrize("failing", ["os.fsync", "os.replace"])
def test_a_failed_write_leaves_the_original_and_no_leftovers(project, run, monkeypatch, failing):
    def fail(*args):
        raise OSError("disco lleno")

    monkeypatch.setattr(failing, fail)

    code, _, errors = run()

    assert code and "disco lleno" in errors
    assert (project / "media.py").read_bytes() == CODE
    assert leftovers(project) == ["media.py"]


def test_checks_again_right_before_replacing(project, run, monkeypatch):
    fsync = os.fsync

    def change_meanwhile(descriptor):
        fsync(descriptor)
        (project / "media.py").write_bytes(CODE + b"# otro\n")

    monkeypatch.setattr(os, "fsync", change_meanwhile)

    code, _, errors = run()

    assert code and "ha cambiado" in errors
    assert (project / "media.py").read_bytes() == CODE + b"# otro\n"
    assert leftovers(project) == ["media.py"]


@pytest.mark.parametrize("written", [True, False])
def test_the_cancel_message_says_whether_it_was_written(project, run, monkeypatch, written):
    replace = os.replace

    def interrupted(source, target):
        if written:
            replace(source, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupted)

    code, _, errors = run()

    assert code and (project / "media.py").read_bytes() == (GUARDED if written else CODE)
    assert ("ya estaba aplicado" in errors) == written
    assert ("No se ha cambiado nada" in errors) != written


def test_an_error_of_several_lines_keeps_them(run, monkeypatch):
    def fail(*args):
        raise RuntimeError("git no deja leer.\n    git config --add safe.directory x")

    monkeypatch.setattr(change, "check_target", fail)

    _, _, errors = run()

    assert "leer.\n    git config" in errors and "U+000A" not in errors


def test_a_syntax_error_without_line_does_not_name_one():
    assert "None" not in change.syntax_error(b"x = 1\0\n")


def test_keeps_the_permissions(project, run):
    target = project / "media.py"
    if os.name == "nt":  # un permiso propio del archivo, que uno recién creado no heredaría
        subprocess.run(["icacls", str(target), "/grant", "*S-1-1-0:(R)"],
                       check=True, capture_output=True)
        listing = lambda: subprocess.run(["icacls", str(target)], check=True,
                                         capture_output=True).stdout
    else:
        target.chmod(0o754)
        listing = lambda: target.stat().st_mode
    before = listing()

    code, _, errors = run()

    assert code == 0, errors
    assert listing() == before and target.read_bytes() == GUARDED


def test_warns_when_git_ignores_the_file(project, run):
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / ".gitignore").write_text("media.py\n")

    _, out, _ = run(reply="n")

    assert "git" in out and out.index("no lo guarda") < out.index("¿Aplicar")


def test_a_file_that_does_not_fit_is_not_cut(project, run):
    llm = FakeLLM(GUARD)

    code, _, errors = run(llm=llm, config=GenerationConfig(max_context_tokens=60, max_new_tokens=20))

    assert code and "no cabe" in errors and llm.messages is None


def test_the_model_gets_the_whole_file_and_the_signatures_it_imports(project, run):
    (project / "media.py").write_bytes(b"from suma import sumar\n\n\n" + CODE + b"\n\nsumar([])\n")
    (project / "suma.py").write_bytes(b'def sumar(valores):\n    """Suma."""\n    return 0\n')
    llm = FakeLLM(GUARD)

    code, _, errors = run(llm=llm)

    assert code == 0, errors
    prompt = llm.messages[-1]["content"]
    assert "from suma import sumar\n\n\ndef media(valores):\n" in prompt
    assert "def sumar(valores)" in prompt
    assert "no dividas entre cero" in prompt


def test_keys_typed_while_waiting_are_dropped_before_asking(project, run, monkeypatch):
    order = []
    monkeypatch.setattr(change_cli, "_discard_typed_ahead", lambda: order.append("vaciar"))

    run(reply=lambda: order.append("preguntar") or "n")

    assert order == ["vaciar", "preguntar"]


def test_an_empty_file_or_instruction_is_explained(project, run, monkeypatch):
    (project / "vacio.py").write_bytes(b"\n")
    llm = FakeLLM(GUARD)

    code, _, errors = run(file="vacio.py", llm=llm)

    assert code and "vacío" in errors and llm.messages is None
    with pytest.raises(SystemExit, match="vacía"):
        change_cli.main(["media.py", "  ", "--proyecto", str(project)])


@pytest.mark.skipif(os.name != "nt", reason="los flujos alternativos son de NTFS")
def test_never_writes_into_an_alternate_stream(project, run):
    (project / "media.py:flujo").write_bytes(CODE)
    llm = FakeLLM(GUARD)

    code, _, errors = run(file="media.py:flujo", llm=llm)

    assert code and "flujo alternativo" in errors and llm.messages is None
    assert (project / "media.py:flujo").read_bytes() == CODE
