# src/generation/context_builder.py
from __future__ import annotations
from dataclasses import replace
from typing import Callable
from src.retrieval.base import RetrievalResult
from .base import ContextChunk
import logging
import re

logger = logging.getLogger(__name__)

_DELIMITERS = re.compile(r"</?(?:context|question)>|\[DOCUMENT\s+S\d+\]", re.IGNORECASE)

# Órdenes triviales dirigidas al modelo (ES/EN). Defensa básica, no infalible.
_INJECTION = re.compile(
    r"\b(?:ignor\w*|olvid\w*|disregard|forget)\b[^.\n]{0,60}"
    r"\b(?:instrucciones|instructions|prompts?|reglas|rules)\b[^.\n]*[.\n]?"
    r"|\b(?:you are now|ahora eres|new instructions|nuevas instrucciones)\b[^.\n]*[.\n]?",
    re.IGNORECASE,
)
REMOVED = "[instruction-like text removed]"

# Firmas de lo importado y lista de lo que no se lee. Entran después del código, que no desplazan,
# y ocupan como mucho esta parte del presupuesto, aunque para ello usen el margen del prompt.
DEPENDENCY_TYPES = {"signature", "imports"}
DEPENDENCY_SHARE = 1 / 3


def sanitize(text: str) -> str:
    """Neutraliza delimitadores del prompt y órdenes obvias dentro de un documento (§7.3)."""
    text, n = _INJECTION.subn(REMOVED, text)
    if n:
        logger.warning("Posible inyección en un documento: %d fragmento(s) eliminado(s)", n)
    return _DELIMITERS.sub(lambda m: m.group(0)[0] + "\u200b" + m.group(0)[1:], text)

def format_chunk(ref: str, payload: dict) -> str:
    # El nombre de un archivo del proyecto también es dato ajeno.
    source = sanitize(payload.get("source", ""))
    lines = [f"[DOCUMENT {ref}]", f"Source: {source}"]
    if payload.get("origin") == "project":
        lines.append("Origin: current code of the user's project")
    ctype = payload.get("content_type")
    if ctype:
        lines.append(f"Type: {ctype}")
    if payload.get("language"):
        lines.append(f"Language: {payload['language']}")
    if payload.get("parent"):
        lines.append(f"Parent: {payload['parent']}")
    if payload.get("section"):
        key = "Element" if ctype == "code" else "Section"
        lines.append(f"{key}: {payload['section']}")
    start, end = payload.get("start_line"), payload.get("end_line")
    if start is not None and end is not None:
        lines.append(f"Lines: {start}-{end}")
    lines += ["", "Content:", sanitize(payload.get("content", ""))]
    return "\n".join(lines)


def _cut(payload: dict, length: int) -> dict:
    """El payload con solo los primeros `length` caracteres, y sus líneas al día."""
    content = payload.get("content", "")[:length]
    start = payload.get("start_line")
    end = None if start is None else start + content.rstrip("\n").count("\n")
    return {**payload, "content": content, "end_line": end}


def _trim(ref: str, payload: dict, count_tokens: Callable[[str], int], max_tokens: int
          ) -> dict | None:
    """La parte del principio que cabe, acabada en línea entera si se puede; None si nada cabe."""
    content = payload.get("content", "")
    low, high = 0, len(content)
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(format_chunk(ref, _cut(payload, middle))) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    line_end = content.rfind("\n", 0, low)
    if line_end > 0:
        low = line_end
    return _cut(payload, low) if content[:low].strip() else None


def build_context(
    results: list[RetrievalResult],
    count_tokens: Callable[[str], int],
    max_tokens: int = 2500,
    max_chunks: int = 5,
    room: int | None = None,
) -> list[ContextChunk]:
    """Selecciona fragmentos en orden RRF dentro del presupuesto.
    Si un fragmento no cabe, se descarta y se prueba con el siguiente; del archivo que se ha
    pedido (`requested`), el primero entra recortado.
    Después entran la lista de importaciones y las firmas, en lo que quede libre de `room`
    (todo lo que admite el prompt), sin contar para `max_chunks`."""
    selected: list[ContextChunk] = []
    used = 0
    for r in results:
        if len(selected) >= max_chunks:
            break
        payload = r.payload
        if payload.get("content_type") in DEPENDENCY_TYPES:
            continue
        ref = f"S{len(selected) + 1}"
        text = format_chunk(ref, payload)
        n = count_tokens(text)
        if used + n > max_tokens:
            if selected or not payload.get("requested"):
                continue
            payload = _trim(ref, payload, count_tokens, max_tokens)
            if not payload:
                continue
            text = format_chunk(ref, payload)
            n = count_tokens(text)
        selected.append(_chunk(ref, r.chunk_id, payload, text, n))
        used += n
    dependencies = [r for r in results if r.payload.get("content_type") in DEPENDENCY_TYPES]
    if dependencies:
        _add_dependencies(selected, dependencies, count_tokens, max_tokens,
                          max_tokens if room is None else room)
    return selected


def _chunk(ref: str, chunk_id: str, payload: dict, text: str, tokens: int) -> ContextChunk:
    return ContextChunk(
        ref=ref, chunk_id=chunk_id, text=text, tokens=tokens,
        source=payload.get("source", ""),
        start_line=payload.get("start_line"),
        end_line=payload.get("end_line"),
        origin=payload.get("origin", "manual"),
    )


def _add_dependencies(selected: list[ContextChunk], dependencies: list[RetrievalResult],
                      count_tokens: Callable[[str], int], max_tokens: int, room: int) -> None:
    """Añade lo que quepa sin quitar nada de lo ya elegido ni repetirlo; las firmas que quepan
    enteras dentro de `max_tokens` se cambian por la definición."""
    code = [c for c in selected if c.origin == "project" and c.start_line is not None]
    used = sum(c.tokens for c in selected)
    free = min(int(max_tokens * DEPENDENCY_SHARE), room - used)
    expandable: list[tuple[int, dict]] = []  # posición en `selected` y payload
    for r in dependencies:
        ref = f"S{len(selected) + 1}"
        payload = r.payload
        shown = [(c.start_line, c.end_line) for c in code if c.source == payload.get("source")
                 and c.start_line <= payload.get("end_line", 0)
                 and payload.get("start_line", 0) <= c.end_line]
        if shown:
            content = payload["signature_without"](shown)
            if not content:
                continue
            payload = {**payload, "content": content, "body": None}
        text = format_chunk(ref, payload)
        n = count_tokens(text)
        if n > free and payload["content_type"] == "imports":
            content = payload["content"]
            while n > free and ", " in content:  # se quitan nombres enteros del final
                content = content.rsplit(", ", 1)[0]
                text = format_chunk(ref, {**payload, "content": f"{content}, …"})
                n = count_tokens(text)
        if n > free:
            continue
        if payload.get("body"):
            expandable.append((len(selected), payload))
        selected.append(_chunk(ref, r.chunk_id, payload, text, n))
        used += n
        free -= n
    for position, payload in expandable:
        chunk = selected[position]
        text = format_chunk(chunk.ref, {**payload, "content": payload["body"],
                                        "content_type": "code"})
        n = count_tokens(text)
        if used - chunk.tokens + n <= max_tokens:
            used += n - chunk.tokens
            selected[position] = replace(chunk, text=text, tokens=n)
