"""Descarga de manuales sin red: cada URL se sirve desde memoria."""
import io
import tarfile
import urllib.request
import zipfile
from dataclasses import replace
from pathlib import Path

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
    # Los manuales de prueba son de juguete; los mínimos reales tienen su propio test.
    for name, manual in REAL_CATALOG.items():
        monkeypatch.setitem(manuals.CATALOG, name, replace(manual, min_pages=1, min_bytes=1))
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


REAL_CATALOG = dict(manuals.CATALOG)


def saved(folder):
    """Archivos que hay, sin contar la marca de las carpetas descargadas."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and p.name != manuals.MARK)


def as_downloaded(folder, *files):
    """Deja `folder` como la habría dejado la orden."""
    for name in files:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("antigua")
    (folder / manuals.MARK).write_text("\n".join(files), encoding="utf-8")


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
    as_downloaded(tmp_path / "python", "whatsnew/changelog.md", "contents.md")
    as_downloaded(tmp_path / "typescript", "release-notes/TypeScript 5.0.md")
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


def test_typescript_trae_la_referencia_de_tsconfig_y_no_las_paginas_sustituidas(web, tmp_path):
    web[manuals.CATALOG["typescript"].source()] = tar_of({
        "t/packages/documentation/copy/en/handbook-v1/Generics.md": "# Generics",
        "t/packages/documentation/copy/en/intro.md": "# Documentación",
        "t/packages/documentation/copy/en/reference/Advanced Types.md": "# Advanced Types",
        "t/packages/documentation/copy/en/reference/Enums.md": "# Enums",
        "t/packages/tsconfig-reference/copy/en/intro.md": "Intro",
        "t/packages/tsconfig-reference/copy/en/options/strictNullChecks.md":
            "\ufeff---\ndisplay: \"Strict Null Checks\"\n---\nTexto sin el nombre.",
        "t/packages/tsconfig-reference/copy/en/options/typeAcquisition/include.md": "Texto",
        "t/packages/tsconfig-reference/copy/en/options/enable.md": "Texto",
        "t/packages/tsconfig-reference/copy/es/options/strict.md": "Texto",
        "t/packages/tsconfig-reference/scripts/README.md": "# Herramientas",
    })

    manuals.download_manual("typescript", tmp_path)

    assert saved(tmp_path) == [
        "typescript/intro.md",
        "typescript/reference/Enums.md",
        "typescript/tsconfig/intro.md",
        "typescript/tsconfig/options/enable.md",
        "typescript/tsconfig/options/strictNullChecks.md",
        "typescript/tsconfig/options/typeAcquisition/include.md",
    ]
    options = tmp_path / "typescript" / "tsconfig" / "options"
    assert (options / "strictNullChecks.md").read_text(encoding="utf-8") == (
        '# strictNullChecks\n\n---\ndisplay: "Strict Null Checks"\n---\nTexto sin el nombre.')
    assert (options / "enable.md").read_text(encoding="utf-8").startswith("# typeAcquisition.enable\n")
    assert (options / "typeAcquisition" / "include.md").read_text(encoding="utf-8").startswith(
        "# typeAcquisition.include\n")
    assert (tmp_path / "typescript" / "tsconfig" / "intro.md").read_text(encoding="utf-8") == "Intro"


def test_de_postgresql_guarda_el_pdf_de_la_version_actual(web, tmp_path):
    web["https://www.postgresql.org/docs/"] = (
        b'<a href="/files/documentation/pdf/20/postgresql-20-A4.pdf">beta</a>'
        b'<a href="/docs/current/index.html">Current</a>'
        b'<a href="/files/documentation/pdf/19/postgresql-19-A4.pdf">A4 PDF</a>'
    )
    web["https://www.postgresql.org/files/documentation/pdf/19/postgresql-19-A4.pdf"] = b"%PDF-1.7 manual"

    manuals.download_manual("postgresql", tmp_path)

    assert saved(tmp_path) == ["postgresql/postgresql.pdf"]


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


def python_zip(web, files):
    web["https://docs.python.org/3/download.html"] = b'<a href="archives/python-9.9-docs-text.zip">x</a>'
    web["https://docs.python.org/3/archives/python-9.9-docs-text.zip"] = zip_of(files)


def outside_path(folder):
    """Ruta absoluta sin letra de unidad, para que solo la delate dónde acaba."""
    return folder.as_posix().removeprefix(folder.drive)


@pytest.mark.parametrize("name", [
    "p/../../../../fuera.txt",
    "p/a/../../../../../fuera.txt",
    "p//{outside}/fuera.txt",  # al quitar la primera carpeta queda una ruta absoluta
    "p/..\\..\\..\\fuera.txt",
    "p/pagina:fuera.txt",  # flujo alternativo de NTFS
])
def test_nada_del_zip_se_escribe_fuera_de_la_carpeta_del_manual(web, tmp_path, name):
    library = tmp_path / "biblioteca"
    python_zip(web, {"p/library/os.txt": "os", name.format(outside=outside_path(tmp_path)): "x"})

    with pytest.raises(manuals.DownloadError, match="fuera de su carpeta"):
        manuals.download_manual("python", library)

    assert saved(tmp_path) == []


@pytest.mark.parametrize("name", [
    "/{outside}/fuera.md",  # doble barra tras la carpeta
    "dentro\\fuera.md",
])
def test_tampoco_desde_un_tar(web, tmp_path, name):
    library = tmp_path / "biblioteca"
    web[manuals.CATALOG["javascript"].source()] = tar_of({f"c/files/en-us/web/javascript/{name.format(outside=outside_path(tmp_path))}": "x"})

    with pytest.raises(manuals.DownloadError, match="fuera de su carpeta"):
        manuals.download_manual("javascript", library)

    assert saved(tmp_path) == []


def test_el_nombre_del_pdf_no_sale_del_enlace(web, tmp_path):
    web["https://www.postgresql.org/docs/"] = (
        b'<a href="/docs/current/">C</a><a href="/x/..\\..\\..\\fuera-A4.pdf">A4</a>')
    web["https://www.postgresql.org/x/..\\..\\..\\fuera-A4.pdf"] = b"%PDF-1.7 manual"

    manuals.download_manual("postgresql", tmp_path / "biblioteca")

    assert saved(tmp_path) == ["biblioteca/postgresql/postgresql.pdf"]


def test_los_minimos_quedan_holgados_bajo_lo_descargado():
    today = {"python": 526, "javascript": 1350, "react": 182}
    for name, pages in today.items():
        assert pages * 0.4 < REAL_CATALOG[name].min_pages < pages * 0.6
    # TypeScript junta 79 páginas de documentación y 154 de tsconfig: el mínimo salta si falta una de las dos.
    assert 154 < REAL_CATALOG["typescript"].min_pages < 233 * 0.8
    assert 5_000_000 < REAL_CATALOG["postgresql"].min_bytes < 10_000_000


def test_un_manual_casi_vacio_no_sustituye_al_bueno(web, tmp_path, monkeypatch):
    web[REACT_URL] = GOOD
    manuals.download_manual("react", tmp_path)
    monkeypatch.setitem(manuals.CATALOG, "react", replace(manuals.CATALOG["react"], min_pages=3))
    web[REACT_URL] = tar_of({f"r/src/content/learn/{n}.md": "x" for n in range(2)})

    with pytest.raises(manuals.DownloadError, match="fuente parece haber cambiado.*conserva la versión anterior"):
        manuals.download_manual("react", tmp_path)
    assert saved(tmp_path) == ["react/learn/vieja.md"]

    web[REACT_URL] = tar_of({f"r/src/content/learn/{n}.md": "x" for n in range(3)})
    assert manuals.download_manual("react", tmp_path) == 3


def test_las_paginas_sin_texto_ni_se_guardan_ni_cuentan(web, tmp_path, monkeypatch):
    monkeypatch.setitem(manuals.CATALOG, "react", replace(manuals.CATALOG["react"], min_pages=3))
    web[REACT_URL] = tar_of({
        "r/src/content/learn/vacia.md": "",
        "r/src/content/learn/blanca.md": " \n\n",
        "r/src/content/learn/solo-nombre.md": "\ufeff---\r\ntitle: Nombre\r\n---\r\n\r\n",
        "r/src/content/learn/descrita.md": '---\noneline: "Qué hace"\n---\n',
        "r/src/content/learn/con-texto.md": "---\ntitle: Nombre\n---\nTexto",
    })

    with pytest.raises(manuals.DownloadError, match="solo trae 2 páginas"):
        manuals.download_manual("react", tmp_path)

    monkeypatch.setitem(manuals.CATALOG, "react", replace(manuals.CATALOG["react"], min_pages=2))
    assert manuals.download_manual("react", tmp_path) == 2
    assert saved(tmp_path) == ["react/learn/con-texto.md", "react/learn/descrita.md"]


def test_no_se_sustituye_si_en_disco_faltan_paginas(web, tmp_path, monkeypatch):
    web[REACT_URL] = GOOD
    manuals.download_manual("react", tmp_path)
    web[REACT_URL] = tar_of({f"r/src/content/learn/{name}.md": name for name in ("a", "b")})
    copy = manuals._copy

    def another_download_deletes_what_was_extracted(source, destination, limit):
        if destination.name == "b.md":
            (destination.parent / "a.md").unlink()
        return copy(source, destination, limit)

    monkeypatch.setattr(manuals, "_copy", another_download_deletes_what_was_extracted)

    with pytest.raises(manuals.DownloadError, match="incompleta"):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/vieja.md"]


def test_una_marca_ilegible_explica_que_hacer(web, tmp_path):
    web[REACT_URL] = GOOD
    manuals.download_manual("react", tmp_path)
    (tmp_path / "react" / manuals.MARK).write_bytes(b"\xff\xfe\x00roto")

    with pytest.raises(manuals.DownloadError, match="Muévela o cámbiale el nombre"):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/vieja.md"]


def test_un_pdf_demasiado_pequeño_no_se_guarda(web, tmp_path, monkeypatch):
    monkeypatch.setitem(manuals.CATALOG, "postgresql", replace(manuals.CATALOG["postgresql"], min_bytes=100))
    web["https://www.postgresql.org/docs/"] = b'<a href="/docs/current/">C</a><a href="/x/pg-A4.pdf">A4</a>'
    web["https://www.postgresql.org/x/pg-A4.pdf"] = b"%PDF-1.7 casi nada"

    with pytest.raises(manuals.DownloadError, match="fuente parece haber cambiado"):
        manuals.download_manual("postgresql", tmp_path)

    assert saved(tmp_path) == []


@pytest.mark.parametrize("downloaded_before, extra, reason", [
    (False, "mis-apuntes.md", "no la ha creado esta orden"),
    (True, "mis-apuntes.md", "mis-apuntes.md"),
    (True, "learn/.mio", ".mio"),
])
def test_no_borra_archivos_que_no_sean_de_la_descarga(web, tmp_path, downloaded_before, extra, reason):
    web[REACT_URL] = GOOD
    if downloaded_before:
        manuals.download_manual("react", tmp_path)
    (tmp_path / "react" / extra).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "react" / extra).write_text("de otro")
    before = saved(tmp_path)

    with pytest.raises(manuals.DownloadError, match=reason):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == before
    assert (tmp_path / "react" / extra).read_text() == "de otro"
    assert [p.name for p in tmp_path.iterdir()] == ["react"]


def test_no_borra_un_archivo_que_se_llame_como_el_manual(web, tmp_path):
    (tmp_path / "react").write_text("mío")
    web[REACT_URL] = GOOD

    with pytest.raises(manuals.DownloadError, match="no la ha creado esta orden"):
        manuals.download_manual("react", tmp_path)

    assert (tmp_path / "react").read_text() == "mío"


def test_una_carpeta_vacia_se_puede_usar(web, tmp_path):
    (tmp_path / "react").mkdir()
    web[REACT_URL] = GOOD

    manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/vieja.md"]


def test_no_pierde_lo_que_se_añada_mientras_descarga(web, tmp_path, monkeypatch):
    web[REACT_URL] = GOOD
    manuals.download_manual("react", tmp_path)
    open_url = manuals._open

    def add_a_file_while_downloading(url):
        (tmp_path / "react" / "mis-apuntes.md").write_text("mío")
        return open_url(url)

    monkeypatch.setattr(manuals, "_open", add_a_file_while_downloading)

    with pytest.raises(manuals.DownloadError, match="mis-apuntes.md"):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/vieja.md", "react/mis-apuntes.md"]


@pytest.mark.parametrize("failure, raised", [
    (PermissionError("Acceso denegado"), manuals.DownloadError),
    (KeyboardInterrupt(), KeyboardInterrupt),
])
def test_si_falla_el_cambio_de_carpetas_vuelve_la_anterior(web, tmp_path, monkeypatch, failure, raised):
    web[REACT_URL] = GOOD
    manuals.download_manual("react", tmp_path)
    web[REACT_URL] = tar_of({"r/src/content/learn/nueva.md": "2"})
    rename = Path.rename

    def fail_on_the_new_version(path, target):
        if path.name == "manual":
            raise failure
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_on_the_new_version)

    with pytest.raises(raised):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == ["react/learn/vieja.md"]
    assert [p.name for p in tmp_path.iterdir()] == ["react"]


def test_un_archivo_abierto_explica_que_hacer(web, tmp_path, monkeypatch):
    def denied(path, target):
        raise PermissionError("Acceso denegado")

    web[REACT_URL] = GOOD
    monkeypatch.setattr(Path, "rename", denied)

    with pytest.raises(manuals.DownloadError, match="Cierra los programas"):
        manuals.download_manual("react", tmp_path)


def test_la_carpeta_provisional_es_oculta_y_se_limpian_las_huerfanas(web, tmp_path, monkeypatch):
    (tmp_path / ".descarga-react-huerfana").mkdir()
    web[REACT_URL] = GOOD
    open_url = manuals._open
    seen = []

    def look(url):
        seen.extend(p.name for p in tmp_path.iterdir())
        return open_url(url)

    monkeypatch.setattr(manuals, "_open", look)

    manuals.download_manual("react", tmp_path)

    assert seen and all(name.startswith(".descarga-react-") for name in seen)
    assert ".descarga-react-huerfana" not in seen
    assert [p.name for p in tmp_path.iterdir()] == ["react"]


@pytest.mark.parametrize("limit", ["MAX_DOWNLOAD_BYTES", "MAX_PAGES_BYTES"])
def test_hay_un_tope_para_la_descarga_y_para_lo_descomprimido(web, tmp_path, monkeypatch, limit):
    files = {"r/src/content/learn/a.md": "a" * 600, "r/src/content/learn/b.md": "b" * 600}
    if limit == "MAX_DOWNLOAD_BYTES":
        files["r/relleno"] = "".join(map(str, range(2000)))
    web[REACT_URL] = tar_of(files)
    monkeypatch.setattr(manuals, limit, 1000)

    with pytest.raises(manuals.DownloadError, match="demasiado grande"):
        manuals.download_manual("react", tmp_path)

    assert saved(tmp_path) == []


@pytest.mark.parametrize("final_url, accepted", [("https://otro.sitio/a", True), ("http://otro.sitio/a", False)])
def test_la_direccion_final_tiene_que_seguir_siendo_https(monkeypatch, final_url, accepted):
    response = Response(b"")
    response.url = final_url
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: response)

    if accepted:
        assert manuals._open("https://sitio/a") is response
    else:
        with pytest.raises(manuals.DownloadError, match="https"):
            manuals._open("https://sitio/a")


def test_recupera_la_version_anterior_si_un_corte_la_dejo_apartada(web, tmp_path):
    as_downloaded(tmp_path / ".react-anterior", "vieja.md")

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
