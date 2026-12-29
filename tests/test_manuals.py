"""Descarga de manuales sin red: cada URL se sirve desde memoria."""
import io
import tarfile
import zipfile

import pytest

from scripts import manuals as script
from src import manuals


class Response(io.BytesIO):
    def __init__(self, body: bytes, declared_length: int | None = None):
        super().__init__(body)
        self.headers = {} if declared_length is None else {"Content-Length": str(declared_length)}


@pytest.fixture
def web(monkeypatch):
    pages = {}

    def open_url(url):
        if url not in pages:
            raise OSError(f"sin conexión: {url}")
        body = pages[url]
        return Response(*body) if isinstance(body, tuple) else Response(body)

    monkeypatch.setattr(manuals, "_open", open_url)
    return pages


def zip_of(files: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def tar_of(files: dict, links: dict | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            archive.addfile(info, io.BytesIO(text.encode()))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            archive.addfile(info)
    return buffer.getvalue()


REACT = manuals.CATALOG["react"].source
REACT_URL = REACT()


def saved(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_guarda_solo_las_paginas_de_documentacion(web, tmp_path):
    web[REACT_URL] = tar_of(
        {
            "react.dev-main/src/content/learn/index.md": "# Aprende",
            "react.dev-main/src/content/reference/react/useState.md": "# useState",
            "react.dev-main/src/content/blog/2020/news.md": "# Noticia",
            "react.dev-main/src/content/learn/photo.png": "x",
            "react.dev-main/README.md": "# Repositorio",
            "react.dev-main/src/components/Page.tsx": "x",
        },
        links={"react.dev-main/src/content/learn/link.md": "../../../../../secret.md"},
    )

    pages = manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/index.md", "react/reference/react/useState.md"]
    assert pages == 2


def test_del_zip_de_python_guarda_los_textos_como_markdown(web, tmp_path):
    web["https://docs.python.org/3/download.html"] = b'<a href="archives/python-9.9-docs-text.zip">x</a>'
    web["https://docs.python.org/3/archives/python-9.9-docs-text.zip"] = zip_of({
        "python-9.9-docs-text/library/os.txt": "os",
        "python-9.9-docs-text/faq/contents.txt": "faq",
        "python-9.9-docs-text/about.html": "no",
    })

    manuals.download_manual("python", tmp_path)

    assert saved(tmp_path) == ["python/faq/contents.md", "python/library/os.md"]


def test_repetir_la_descarga_quita_las_paginas_que_ya_no_entran_en_el_catalogo(web, tmp_path):
    for old in ("python/whatsnew/changelog.md", "python/contents.md", "typescript/release-notes/TypeScript 5.0.md"):
        (tmp_path / old).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / old).write_text("antigua")
    web["https://docs.python.org/3/download.html"] = b'<a href="archives/python-9.9-docs-text.zip">x</a>'
    web["https://docs.python.org/3/archives/python-9.9-docs-text.zip"] = zip_of({
        "p/library/os.txt": "os",
        "p/contents.txt": "indice",
        "p/whatsnew/9.9.txt": "novedades",
        "p/whatsnew/changelog.txt": "cambios",
    })
    web[manuals.CATALOG["typescript"].source()] = tar_of({
        "t/packages/documentation/copy/en/handbook-v2/Basics.md": "# Basics",
        "t/packages/documentation/copy/en/release-notes/TypeScript 5.0.md": "# 5.0",
    })

    manuals.download_manual("python", tmp_path)
    manuals.download_manual("typescript", tmp_path)

    assert saved(tmp_path) == ["python/library/os.md", "typescript/handbook-v2/Basics.md"]


def test_de_postgresql_guarda_el_pdf_de_la_version_actual(web, tmp_path):
    web["https://www.postgresql.org/docs/"] = (
        b'<a href="/files/documentation/pdf/20/postgresql-20-A4.pdf">beta</a>'
        b'<a href="/docs/current/index.html">Current</a>'
        b'<a href="/files/documentation/pdf/19/postgresql-19-A4.pdf">A4 PDF</a>'
    )
    web["https://www.postgresql.org/files/documentation/pdf/19/postgresql-19-A4.pdf"] = b"%PDF-1.7 manual"

    manuals.download_manual("postgresql", tmp_path)

    assert saved(tmp_path) == ["postgresql/postgresql-19-A4.pdf"]


def test_de_postgresql_no_guarda_lo_que_no_sea_un_pdf(web, tmp_path):
    web["https://www.postgresql.org/docs/"] = b'<a href="/docs/current/">C</a><a href="/x/pg-A4.pdf">A4</a>'
    web["https://www.postgresql.org/x/pg-A4.pdf"] = b"<html>en mantenimiento</html>"

    with pytest.raises(manuals.DownloadError):
        manuals.download_manual("postgresql", tmp_path)

    assert saved(tmp_path) == []


def test_repetir_la_descarga_sustituye_el_manual(web, tmp_path):
    web[REACT_URL] = tar_of({"r/src/content/learn/vieja.md": "1"})
    manuals.download_manual("react", tmp_path)
    web[REACT_URL] = tar_of({"r/src/content/learn/nueva.md": "2"})
    manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/nueva.md"]
    assert [p.name for p in tmp_path.iterdir()] == ["react"]


GOOD = tar_of({"r/src/content/learn/vieja.md": "1"})


@pytest.mark.parametrize("body", [
    None,  # sin conexión
    b"<html>error</html>",
    tar_of({"r/src/content/learn/nueva.md": "2" * 5000})[:-20],  # archivo cortado
    (tar_of({"r/src/content/learn/nueva.md": "2"}), 10**6),  # menos bytes de los anunciados
    tar_of({"r/README.md": "sin documentación"}),
    tar_of({"r/src/content/learn/nueva.md": "2", "r/src/content/learn/../../../../fuera.md": "x"}),
    tar_of({"r/src/content/learn/..\\..\\..\\..\\fuera.md": "x"}),
    tar_of({"/r/src/content/learn/fuera.md": "x"}),
    tar_of({"r/src/content/learn/C:/fuera.md": "x"}),
])
def test_si_falla_se_conserva_la_version_anterior(web, tmp_path, body):
    library = tmp_path / "biblioteca"
    web[REACT_URL] = GOOD
    manuals.download_manual("react", library)
    if body is None:
        del web[REACT_URL]
    else:
        web[REACT_URL] = body

    with pytest.raises(manuals.DownloadError):
        manuals.download_manual("react", library)

    assert saved(tmp_path) == ["biblioteca/react/learn/vieja.md"]
    assert [p.name for p in library.iterdir()] == ["react"]


def test_recupera_la_version_anterior_si_un_corte_la_dejo_apartada(web, tmp_path):
    backup = tmp_path / ".react-anterior"
    backup.mkdir()
    (backup / "vieja.md").write_text("1")

    with pytest.raises(manuals.DownloadError):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/vieja.md"]


def test_si_no_se_puede_escribir_en_la_biblioteca_lo_explica(web, tmp_path):
    not_a_folder = tmp_path / "biblioteca"
    not_a_folder.write_text("")

    with pytest.raises(manuals.DownloadError):
        manuals.download_manual("react", not_a_folder)


def test_sin_argumentos_enseña_el_catalogo_con_idioma_y_licencia(web, capsys):
    script.main([])

    out = capsys.readouterr().out
    for name, manual in manuals.CATALOG.items():
        assert name in out and manual.language in out and manual.license in out


def test_un_manual_que_falla_no_impide_los_demas(web, tmp_path, capsys):
    web[REACT_URL] = GOOD

    with pytest.raises(SystemExit) as exit_info:
        script.main(["python", "react", "--docs-dir", str(tmp_path)])

    assert exit_info.value.code == 1
    assert saved(tmp_path) == ["manuales/react/learn/vieja.md"]
    assert "No se ha podido descargar python" in capsys.readouterr().out


def test_un_nombre_que_no_esta_en_el_catalogo_no_descarga_nada(web, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        script.main(["react", "cobol", "--docs-dir", str(tmp_path)])

    assert "cobol" in str(exit_info.value.code)
    assert saved(tmp_path) == []
