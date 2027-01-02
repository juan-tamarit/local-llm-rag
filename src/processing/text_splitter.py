"""Chunker de documentación y texto plano orientado a la estructura Markdown."""

import re
import uuid
from bisect import bisect_left, bisect_right
from typing import List, Optional, Tuple

from src.ingestion.base import ExtractedDocument
from src.processing.base import BaseChunker, Chunk, ChunkMetadata

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*?)[ \t]*$")
_CLOSING_HASHES_RE = re.compile(r"[ \t]+#+$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")

Span = Tuple[int, int]
# (inicio, línea sin \r, dentro de bloque de código, fin de línea)
Row = Tuple[int, str, bool, int]


class RecursiveTextSplitter(BaseChunker):
  """Fragmentador por encabezados, con división por párrafos de las secciones largas."""

  def __init__(
      self,
      target_chunk_size: int = 500,
      max_chunk_size: int = 800,
      overlap: int = 80,
  ):
    """Los tamaños se miden en caracteres.

    Args:
        target_chunk_size: al dividir una sección larga, se cierra el fragmento
            cuando alcanza este tamaño.
        max_chunk_size: tamaño máximo de un chunk.
        overlap: se repiten al inicio del siguiente fragmento los últimos
            párrafos completos que quepan en este número de caracteres.
    """
    self.target_chunk_size = target_chunk_size
    self.max_chunk_size = max_chunk_size
    self.overlap = overlap

  def chunk(self, document: ExtractedDocument) -> List[Chunk]:
    text = document.raw_content
    if not text.strip():
      return []
    rows = self._scan(text)
    positions = [r[0] for r in rows]

    chunks: List[Chunk] = []
    for start, end, title, parent in self._sections(text, rows):
      for s, e in self._split_span(text, rows, positions, start, end):
        s, e = self._trim(text, s, e)
        content = text[s:e]
        if not re.search(r"\w", content):
          continue
        idx = len(chunks)
        chunk_uuid = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{document.document_id}_chunk_{idx}")
        )
        metadata = ChunkMetadata(
            format=document.metadata.format,
            start_line=bisect_right(positions, s),
            end_line=bisect_right(positions, e),
            section=title,
            parent=parent,
            extra_info=document.metadata.extra_info.copy(),
        )
        chunks.append(
            Chunk(
                chunk_id=chunk_uuid,
                document_id=document.document_id,
                content=content,
                source=document.source,
                content_type=document.content_type,
                language=document.language,
                metadata=metadata,
            )
        )
    return chunks

  @staticmethod
  def _scan(text: str) -> List[Row]:
    """Recorre las líneas marcando las que están dentro de bloques de código."""
    rows: List[Row] = []
    pos = 0
    fence: Optional[str] = None
    for line in text.split("\n"):
      bare = line.rstrip("\r")
      protected = False
      if fence is None:
        m = _FENCE_RE.match(bare)
        if m:
          fence = m.group(1)
          protected = True
      else:
        protected = True
        stripped = bare.strip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
          fence = None
      rows.append((pos, bare, protected, pos + len(line)))
      pos += len(line) + 1
    return rows

  def _sections(self, text: str, rows: List[Row]) -> List[Tuple[int, int, Optional[str], Optional[str]]]:
    """Secciones (inicio, fin, título, padre). Un título sin cuerpo se une a la sección siguiente."""
    heads = []
    for pos, line, protected, _ in rows:
      if protected:
        continue
      m = _HEADING_RE.match(line)
      if m:
        title = _CLOSING_HASHES_RE.sub("", m.group(2)).strip()
        heads.append((pos, len(m.group(1)), title))

    raw = []  # (inicio, fin, título, padre, solo_encabezado)
    if not heads or heads[0][0] > 0:
      raw.append((0, heads[0][0] if heads else len(text), None, None, False))
    stack: List[Tuple[int, str]] = []
    for n, (pos, level, title) in enumerate(heads):
      end = heads[n + 1][0] if n + 1 < len(heads) else len(text)
      while stack and stack[-1][0] >= level:
        stack.pop()
      parent = stack[-1][1] if stack else None
      stack.append((level, title))
      body = text[pos:end].partition("\n")[2]
      raw.append((pos, end, title, parent, not body.strip()))

    sections = []
    carry: Optional[int] = None
    for n, (start, end, title, parent, only_heading) in enumerate(raw):
      if carry is not None:
        start, carry = carry, None
      if only_heading and n < len(raw) - 1:
        carry = start
        continue
      sections.append((start, end, title, parent))
    return sections

  def _split_span(self, text, rows, positions, start, end) -> List[Span]:
    start, end = self._trim(text, start, end)
    if start >= end:
      return []
    if end - start <= self.max_chunk_size:
      return [(start, end)]

    units = self._attach_headings(text, self._units(rows, positions, start, end))
    flat: List[Span] = []
    for us, ue in units:
      if ue - us > self.max_chunk_size:
        flat.extend(self._hard_split(text, us, ue))
      else:
        flat.append((us, ue))

    pieces: List[Span] = []
    group: List[Span] = []
    for u in flat:
      if group and (
          group[-1][1] - group[0][0] >= self.target_chunk_size
          or u[1] - group[0][0] > self.max_chunk_size
      ):
        pieces.append((group[0][0], group[-1][1]))
        keep: List[Span] = []
        for g in reversed(group):
          if group[-1][1] - g[0] <= self.overlap:
            keep.insert(0, g)
          else:
            break
        if keep and u[1] - keep[0][0] > self.max_chunk_size:
          keep = []
        group = keep
      group.append(u)
    if group:
      pieces.append((group[0][0], group[-1][1]))
    return pieces

  @staticmethod
  def _units(rows, positions, start, end) -> List[Span]:
    """Párrafos separados por líneas en blanco; un bloque de código es una sola unidad."""
    units: List[Span] = []
    cur_start: Optional[int] = None
    last_end = start
    i = bisect_left(positions, start)
    while i < len(rows) and rows[i][0] < end:
      pos, line, protected, line_end = rows[i]
      if not protected and not line.strip():
        if cur_start is not None:
          units.append((cur_start, last_end))
          cur_start = None
      else:
        if cur_start is None:
          cur_start = pos
        last_end = min(line_end, end)
      i += 1
    if cur_start is not None:
      units.append((cur_start, last_end))
    return units

  @staticmethod
  def _attach_headings(text: str, units: List[Span]) -> List[Span]:
    """Une cada unidad de una sola línea que sea un encabezado con la unidad siguiente."""
    merged: List[Span] = []
    pending: Optional[int] = None
    last = 0
    for us, ue in units:
      seg = text[us:ue]
      is_head = "\n" not in seg and _HEADING_RE.match(seg.rstrip("\r")) is not None
      if pending is not None:
        us, pending = pending, None
      if is_head:
        pending, last = us, ue
        continue
      merged.append((us, ue))
    if pending is not None:
      merged.append((pending, last))
    return merged

  def _hard_split(self, text: str, start: int, end: int) -> List[Span]:
    """Divide una unidad que supera el máximo: por salto de línea, por espacio o en seco."""
    spans: List[Span] = []
    pos = start
    floor = self.max_chunk_size // 4
    while end - pos > self.max_chunk_size:
      limit = pos + self.max_chunk_size
      nl = text.rfind("\n", pos + 1, limit)
      sp = text.rfind(" ", pos + 1, limit)
      if nl > pos + floor:
        cut = nl
      elif sp > pos + floor:
        cut = sp
      else:
        cut = limit
      spans.append((pos, cut))
      pos = cut
      if cut == nl:
        while pos < end and text[pos] in "\r\n":
          pos += 1
      else:
        while pos < end and text[pos] in "\r\n ":
          pos += 1
    if pos < end:
      spans.append((pos, end))
    return spans

  @staticmethod
  def _trim(text: str, start: int, end: int) -> Span:
    """Quita líneas en blanco iniciales y espacios finales, sin perder la sangría."""
    while start < end:
      nl = text.find("\n", start, end)
      if nl == -1 or text[start:nl].strip():
        break
      start = nl + 1
    while end > start and text[end - 1].isspace():
      end -= 1
    return start, end