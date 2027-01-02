"""Pruebas unitarias para el módulo de procesamiento y chunking (Fase 2)."""

import uuid
from src.ingestion.base import DocumentMetadata, ExtractedDocument
from src.processing.code_splitter import CodeSplitter
from src.processing.text_splitter import RecursiveTextSplitter
import re
PARAS = [f"Párrafo {i} " + "palabra " * 40 for i in range(12)]
LONG_DOC = "# Doc\n\n" + "\n\n".join(PARAS)

def test_recursive_text_splitter():
  """Valida la fragmentación recursiva de documentos de prosa/Markdown."""
  markdown_content = (
      "# Título Principal\n\n"
      "Este es el primer párrafo de introducción para probar el chunker.\n\n"
      "## Sección 1\n\n"
      "Aquí tenemos más contenido dentro de la sección 1 para verificar que"
      " respeta los saltos.\n"
  )

  doc_id = str(uuid.uuid4())
  doc = ExtractedDocument(
      document_id=doc_id,
      source="/tmp/documento.md",
      content_type="documentation",
      raw_content=markdown_content,
      language="markdown",
      metadata=DocumentMetadata(format=".md"),
  )

  splitter = RecursiveTextSplitter(
      target_chunk_size=100, max_chunk_size=200, overlap=20
  )
  chunks = splitter.chunk(doc)

  assert len(chunks) > 0
  for chunk in chunks:
    assert chunk.document_id == doc_id
    assert chunk.content_type == "documentation"
    assert chunk.metadata.start_line is not None
    assert chunk.metadata.end_line is not None

  # Verificar que se capturó algún contexto de encabezado
  headings = [c.metadata.section for c in chunks if c.metadata.section]
  assert len(headings) > 0


def test_code_splitter_ast_functions():
  """Valida que CodeSplitter extraiga funciones y clases mediante AST (Tree-sitter)."""
  python_code = (
      "def sumar(a: int, b: int) -> int:\n"
      "    return a + b\n\n"
      "class Calculadora:\n"
      "    def multiplicar(self, x: int, y: int) -> int:\n"
      "        return x * y\n"
  )

  doc_id = str(uuid.uuid4())
  doc = ExtractedDocument(
      document_id=doc_id,
      source="/tmp/math_utils.py",
      content_type="code",
      raw_content=python_code,
      language="python",
      metadata=DocumentMetadata(format=".py"),
  )

  splitter = CodeSplitter(max_chunk_size=500)
  chunks = splitter.chunk(doc)

  assert len(chunks) >= 2

  sections = [c.metadata.section for c in chunks]
  assert "sumar" in sections
  assert any("Calculadora" in str(sec) for sec in sections)

  for chunk in chunks:
    assert chunk.document_id == doc_id
    assert chunk.content_type == "code"
    assert chunk.language == "python"
    assert chunk.metadata.start_line is not None
    assert chunk.metadata.end_line is not None

def _doc(text):
  return ExtractedDocument(
      document_id=str(uuid.uuid4()),
      source="doc.md",
      content_type="documentation",
      raw_content=text,
      language="markdown",
      metadata=DocumentMetadata(format=".md"),
  )


def test_heading_stays_with_body():
  """Un título no debe quedar como chunk aparte de su cuerpo."""
  text = "# A\n\n## B\n\n" + "palabra " * 80
  chunks = RecursiveTextSplitter().chunk(_doc(text))
  assert len(chunks) == 1
  assert "# A" in chunks[0].content and "palabra" in chunks[0].content


def test_no_empty_or_separator_chunks():
  text = "# A\n\n\n\n\n" + "palabra " * 80 + "\n\n\n---\n\n## B\n\ntexto\n"
  chunks = RecursiveTextSplitter().chunk(_doc(text))
  assert chunks
  for c in chunks:
    assert re.search(r"\w", c.content)
    assert c.content.strip() != "---"


def test_hard_split_keeps_indentation():
  """Un bloque largo sin líneas en blanco se corta por línea sin perder la sangría."""
  items = ["  - " + "palabra " * 12 for _ in range(30)]
  text = "# T\n\n" + "\n".join(items)
  chunks = RecursiveTextSplitter().chunk(_doc(text))
  assert len(chunks) > 1
  for c in chunks[1:]:
    assert c.content.startswith("  - ")


def test_section_and_parent():
  text = "# Top\n\ntexto\n\n## Sub\n\ncuerpo"
  chunks = RecursiveTextSplitter().chunk(_doc(text))
  sub = [c for c in chunks if "cuerpo" in c.content][0]
  assert sub.metadata.section == "Sub"
  assert sub.metadata.parent == "Top"


def test_line_numbers_match_source():
  chunks = RecursiveTextSplitter().chunk(_doc(LONG_DOC))
  assert len(chunks) > 1
  lines = LONG_DOC.split("\n")
  for c in chunks:
    parts = c.content.split("\n")
    assert lines[c.metadata.start_line - 1] == parts[0]
    assert lines[c.metadata.end_line - 1].rstrip() == parts[-1]


def test_headings_inside_code_fence_are_ignored():
  text = "# T\n\nIntro.\n\n```bash\n# comentario\nls\n```\n\nFin."
  chunks = RecursiveTextSplitter().chunk(_doc(text))
  assert {c.metadata.section for c in chunks} == {"T"}


def test_long_section_respects_max_and_keeps_all_text():
  splitter = RecursiveTextSplitter()
  chunks = splitter.chunk(_doc(LONG_DOC))
  assert all(len(c.content) <= splitter.max_chunk_size for c in chunks)
  for p in PARAS:
    assert any(p.strip() in c.content for c in chunks)


def _code_doc(text):
  return ExtractedDocument(
      document_id="d",
      source="m.py",
      content_type="code",
      raw_content=text,
      language="python",
      metadata=DocumentMetadata(format=".py"),
  )


LOOSE_CODE = (
    "import os\n"                        # 1
    "from x import y\n"                  # 2
    "\n"
    "LIMIT = 5\n"                        # 4
    "\n"
    "@decorador\n"                       # 6
    "def f():\n"
    "    return LIMIT\n"                 # 8
    "\n"
    "OTRO = 2\n"                         # 10
    "\n"
    "class C:\n"                         # 12
    "    @property\n"
    "    def g(self):\n"
    "        return 1\n"                 # 15
    "\n"
    "if __name__ == '__main__':\n"       # 17
    "    f()\n"
)


def test_code_splitter_indexes_code_outside_definitions_with_its_lines():
  chunks = CodeSplitter().chunk(_code_doc(LOOSE_CODE))
  lines = LOOSE_CODE.splitlines()
  loose = [c for c in chunks if c.metadata.section == "module_root"]
  assert [(c.metadata.start_line, c.metadata.end_line) for c in loose] == [(1, 4), (10, 10), (17, 18)]
  for c in chunks:
    assert c.content == "\n".join(lines[c.metadata.start_line - 1:c.metadata.end_line])


def test_code_splitter_keeps_decorators_with_their_definition():
  chunks = {c.metadata.section: c for c in CodeSplitter().chunk(_code_doc(LOOSE_CODE))}
  assert chunks["f"].content.startswith("@decorador\ndef f")
  assert chunks["C.g"].content.startswith("    @property\n")


def test_code_splitter_keeps_ids_of_definitions():
  chunks = CodeSplitter().chunk(_code_doc(LOOSE_CODE))
  ids = {c.metadata.section: c.chunk_id for c in chunks if c.metadata.section != "module_root"}
  assert ids == {
      name: str(uuid.uuid5(uuid.NAMESPACE_URL, f"d_code_chunk_{i}"))
      for i, name in enumerate(["f", "C", "C.g"])
  }


def test_code_splitter_indexes_file_with_only_imports_or_constants():
  for text in ("import os\nimport sys\n", "A = 1\nB = 2\n"):
    chunks = CodeSplitter().chunk(_code_doc(text))
    assert [(c.content, c.metadata.start_line, c.metadata.end_line) for c in chunks] == [(text, 1, 2)]

def test_line_numbers_do_not_reread_the_document_for_every_chunk():
    """Contar las líneas desde el principio en cada fragmento bloqueaba la cola con pocos MB."""

    class Measured(str):
        read = 0

        def count(self, sub, start=0, end=None):
            Measured.read += (len(self) if end is None else end) - start
            return super().count(sub, start, end)

        def __getitem__(self, key):
            piece = super().__getitem__(key)
            Measured.read += len(piece)
            return piece

    text = Measured("".join(f"# Parte {i}\n\nTexto de la parte {i}.\n\n" for i in range(500)))
    document = ExtractedDocument(document_id="d", source="a.md", content_type="documentation",
                                 raw_content=text, language="markdown",
                                 metadata=DocumentMetadata(format=".md"))

    chunks = RecursiveTextSplitter().chunk(document)

    assert chunks[-1].metadata.start_line == 1 + 4 * 499
    assert Measured.read < 10 * len(text)
