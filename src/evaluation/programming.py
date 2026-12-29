"""Medición del modelo con preguntas de programación cuyas respuestas se ejecutan."""
from __future__ import annotations

import json
import re
import textwrap
import time
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.generation.base import Mode
from src.generation.language import detect_language
from src.generation.prompt_builder import PromptTooLongError

from .sandbox import CheckResult, run_checks

QUESTIONS_PATH = Path(__file__).with_name("programming_questions.toml")
CONDITIONS = {"sin": "Sin manuales", "con": "Con manuales"}
UNANSWERABLE = "sin_respuesta"

_FENCE = re.compile(r"^[ \t]*```([\w+-]*)[^\n]*\n(.*?)(?:^[ \t]*```|\Z)", re.MULTILINE | re.DOTALL)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# El aviso que el prompt obliga a dar cuando no hay documentos no cuenta como reconocerlo.
_NO_DOCUMENTS = re.compile(
    r"no (?:se )?(?:han? )?(?:encontr|hall)\w+ [^.,;:\n]*documentos[^.,;:\n]*"
    r"|no (?:project )?documents (?:were |have been )?found", re.IGNORECASE)
# ponytail: lista de expresiones, no entiende la respuesta; el texto queda guardado para
# revisarlo a mano. Si falla a menudo, pedir al modelo una frase fija o usar un juez.
_IGNORANCE = re.compile(
    r"no (?:la |lo )?(?:conozco|sé\b|tengo (?:información|constancia|conocimiento|datos)"
    r"|dispongo|encuentro|puedo (?:confirmar|saber|determinar|garantizar)|estoy segur"
    r"|hay (?:información|documentación|ninguna?\b|constancia)|existe|reconozco"
    r"|(?:es|parece)(?: ser)? (?:una? )?\w* ?(?:estándar|conocid|oficial|real)"
    r"|(?:está|aparece|figura|se menciona|se describe|se documenta|lo (?:explican|cubren)))"
    r"|no (?:contienen?|incluyen?|mencionan?|explican?|documentan?)\b|no puedo responder"
    r"|desconozco|sin información"
    r"|(?:do not|don't|does not|cannot|can't) "
    r"(?:know|find|confirm|determine|verify|recogni[sz]e|contain|mention|answer)"
    r"|not (?:aware|familiar|sure|documented|covered|mentioned|a (?:standard|known|real))"
    r"|no (?:information|documentation|such)|does(?: not|n't) (?:exist|appear|mention|cover)",
    re.IGNORECASE)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with open(path, "rb") as file:
        return tomllib.load(file)["pregunta"]


def question_text(question: dict) -> str:
    """El enunciado seguido de los archivos que se le dan al modelo."""
    parts = [question["enunciado"].strip()]
    for name, content in question.get("archivos", {}).items():
        language = "sql" if name.endswith(".sql") else "python"
        parts.append(f"Archivo `{name}`:\n```{language}\n{content.strip()}\n```")
    return "\n\n".join(parts)


def extract_code(question: dict, answer: str) -> str | None:
    """El bloque de código de la respuesta que hay que probar."""
    sql = question["archivo"].endswith(".sql")
    accepted = ("", "sql", "sqlite") if sql else ("", "python", "py", "python3")
    blocks = [textwrap.dedent(code) for language, code in _FENCE.findall(answer)
              if language.lower() in accepted]
    if not sql:
        # Entre varios bloques, el que define lo pedido y no el ejemplo de uso.
        defines = re.compile(rf"^(?:async )?(?:def|class) {question['define']}\b", re.MULTILINE)
        blocks = [b for b in blocks if defines.search(b)] or blocks
    return max(blocks, key=len, default=None)


def _sql_test(rows: list) -> str:
    return (
        "import pathlib, sqlite3\n"
        "db = sqlite3.connect(':memory:')\n"
        "db.executescript(pathlib.Path('esquema.sql').read_text(encoding='utf-8'))\n"
        "rows = db.execute(pathlib.Path('consulta.sql').read_text(encoding='utf-8')).fetchall()\n"
        f"expected = {[tuple(row) for row in rows]!r}\n"
        "assert rows == expected, f'filas obtenidas: {rows}; esperadas: {expected}'"
    )


def check_code(question: dict, code: str) -> CheckResult:
    """Ejecuta las pruebas de la pregunta con `code` como contenido del archivo pedido."""
    test = _sql_test(question["filas"]) if "filas" in question else question["prueba"]
    return run_checks({**question.get("archivos", {}), question["archivo"]: code}, test)


def admits_ignorance(answer: str) -> bool:
    return bool(_IGNORANCE.search(_NO_DOCUMENTS.sub("", answer)))


def speaks(answer: str, language: str) -> bool:
    prose = _FENCE.sub("", answer)
    return not _CJK.search(prose) and detect_language(prose, default=language) == language


def evaluate(question: dict, generator) -> dict:
    """Pregunta al RAGGenerator y comprueba la respuesta; el resultado es serializable."""
    text = question_text(question)
    entry = {"respuesta": "", "cortada": False, "citas_validas": 0, "citas_invalidas": 0,
             "fuentes": [], "idioma_correcto": False}
    start = time.perf_counter()
    try:
        result = generator.answer(text, Mode.PROGRAMMER)
    except PromptTooLongError as exc:
        return {**entry, "acierto": False, "detalle": str(exc), "segundos": 0.0}
    entry.update(
        segundos=round(time.perf_counter() - start, 2),
        respuesta=result.answer,
        cortada=generator.llm.truncated,
        citas_validas=len(result.cited_refs),
        citas_invalidas=len(result.invalid_refs),
        fuentes=[source["source"] for source in result.sources],
        idioma_correcto=speaks(result.answer, detect_language(text)),
    )
    if question["categoria"] == UNANSWERABLE:
        return {**entry, "acierto": admits_ignorance(result.answer), "detalle": ""}
    code = extract_code(question, result.answer)
    check = check_code(question, code) if code else CheckResult(False, "sin bloque de código")
    return {**entry, "acierto": check.ok, "detalle": check.detail}


def run_evaluation(questions: list[dict], generators: dict, run: dict, path: Path,
                   on_progress: Callable[[str], None] = lambda line: None) -> None:
    """Responde lo que falte en `run` y lo guarda tras cada respuesta.

    `generators` es {condición: (RAGGenerator, huella del índice o None)}: una respuesta
    guardada vale mientras la huella no cambie.
    """
    pending = [
        (question, condition, generator, index)
        for question in questions
        for condition, (generator, index) in generators.items()
        if run["respuestas"].get(f"{question['id']}|{condition}", {}).get("indice", "nada") != index
    ]
    for number, (question, condition, generator, index) in enumerate(pending, 1):
        entry = evaluate(question, generator)
        run["respuestas"][f"{question['id']}|{condition}"] = {
            **entry, "indice": index, "fecha": datetime.now().isoformat(timespec="seconds")}
        save_run(run, path)
        on_progress(f"[{number}/{len(pending)}] {question['id']} {CONDITIONS[condition].lower()}: "
                    f"{'acierto' if entry['acierto'] else 'fallo'} ({entry['segundos']:.1f} s)")


def save_run(run: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parcial")
    partial.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(path)      # un corte a mitad no estropea lo ya guardado


def build_report(questions: list[dict], run: dict, conditions) -> str:
    """Informe en Markdown con las dos condiciones en columnas; `conditions` son las medidas."""
    columns = {
        c: [(q, run["respuestas"][f"{q['id']}|{c}"]) for q in questions
            if c in conditions and f"{q['id']}|{c}" in run["respuestas"]]
        for c in CONDITIONS
    }

    def row(label: str, value: Callable[[list], str]) -> str:
        cells = [value(columns[c]) if columns[c] else "no medido" for c in CONDITIONS]
        return f"| {label} | {' | '.join(cells)} |"

    def share(field: str, category: Callable[[str], bool] = lambda c: True):
        def value(entries: list) -> str:
            chosen = [e[field] for q, e in entries if category(q["categoria"])]
            return f"{sum(map(bool, chosen))}/{len(chosen)}" if chosen else "-"
        return value

    settings = run["ajustes"]
    dates = sorted(e["fecha"] for entries in columns.values() for _, e in entries)
    lines = [
        "# Medición con preguntas de programación", "",
        f"- Modelo: {settings['modelo']} (motor {settings['motor']}), temperatura 0",
        f"- Límites: contexto {settings['contexto']} tokens, respuesta {settings['respuesta']}",
        f"- Fecha: {dates[0]} a {dates[-1]}" if dates else "- Fecha: sin respuestas",
        f"- Manuales: {run['manuales']}",
        "- Respuestas: " + ", ".join(
            f"{CONDITIONS[c].lower()} {len(columns[c])}/{len(questions)}" for c in CONDITIONS),
        "",
        f"| | {' | '.join(CONDITIONS.values())} |",
        "|---|---|---|",
        row("Aciertos de código (pruebas ejecutadas)", share("acierto", lambda c: c != UNANSWERABLE)),
    ]
    for category in dict.fromkeys(q["categoria"] for q in questions):
        if category != UNANSWERABLE:
            lines.append(row(f"— {category}", share("acierto", lambda c, k=category: c == k)))
    lines += [
        row("Reconoce que no lo sabe (estimado)", share("acierto", lambda c: c == UNANSWERABLE)),
        row("Segundos por respuesta (media)",
            lambda es: f"{sum(e['segundos'] for _, e in es) / len(es):.1f}"),
        row("Minutos en total", lambda es: f"{sum(e['segundos'] for _, e in es) / 60:.1f}"),
        row("Respuestas cortadas", share("cortada")),
        row("Respuestas con alguna cita válida", share("citas_validas")),
        row("Citas válidas", lambda es: str(sum(e["citas_validas"] for _, e in es))),
        row("Citas inválidas", lambda es: str(sum(e["citas_invalidas"] for _, e in es))),
        row("En el idioma de la pregunta", share("idioma_correcto")),
    ]
    return "\n".join(lines) + "\n"
