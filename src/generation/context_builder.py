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

# Firmas de lo importado y lista de lo que no se lee: tienen su propia parte del presupuesto
# para no desplazar al código por el que se pregunta.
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
) -> list[ContextChunk]:
    """Selecciona fragmentos en orden RRF dentro del presupuesto.
    Si un fragmento no cabe, se descarta y se prueba con el siguiente; del archivo que se ha
    pedido (`requested`), el primero entra recortado.
    Las firmas no cuentan para `max_chunks` y ocupan como mucho DEPENDENCY_SHARE; si al final
    sobra sitio, se cambian por la definición entera."""
    selected: list[ContextChunk] = []
    used = dependency_used = others = 0
    signatures: list[tuple[int, dict]] = []  # posición en `selected` y payload
    for r in results:
        ref = f"S{len(selected) + 1}"
        payload = r.payload
        dependency = payload.get("content_type") in DEPENDENCY_TYPES
        if not dependency and others >= max_chunks:
            continue
        text = format_chunk(ref, payload)
        n = count_tokens(text)
        if dependency and dependency_used + n > max_tokens * DEPENDENCY_SHARE:
            continue
        if used + n > max_tokens:
            if selected or not payload.get("requested"):
                continue
            payload = _trim(ref, payload, count_tokens, max_tokens)
            if not payload:
                continue
            text = format_chunk(ref, payload)
            n = count_tokens(text)
        if payload.get("body"):
            signatures.append((len(selected), payload))
        selected.append(ContextChunk(
            ref=ref, chunk_id=r.chunk_id, text=text, tokens=n,
            source=payload.get("source", ""),
            start_line=payload.get("start_line"),
            end_line=payload.get("end_line"),
            origin=payload.get("origin", "manual"),
        ))
        used += n
        if dependency:
            dependency_used += n
        else:
            others += 1
    for position, payload in signatures:
        chunk = selected[position]
        if any(o is not chunk and o.source == chunk.source and o.start_line is not None
               and o.start_line <= chunk.start_line and chunk.end_line <= o.end_line
               for o in selected):
            continue  # el código entero ya está en otro fragmento
        text = format_chunk(chunk.ref, {**payload, "content": payload["body"],
                                        "content_type": "code"})
        n = count_tokens(text)
        if used - chunk.tokens + n <= max_tokens:
            used += n - chunk.tokens
            selected[position] = replace(chunk, text=text, tokens=n)
    return selected