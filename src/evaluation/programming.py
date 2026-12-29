"""Medición del modelo con preguntas de programación cuyas respuestas se ejecutan."""
from __future__ import annotations

import hashlib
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
# Una consulta, quizá precedida de comentarios. El grupo (?>…) no reintenta otros repartos:
# sin él, un modelo que repite comentarios sin parar dejaría colgada la medición.
_QUERY = re.compile(r"\A(?:\s|--[^\n]*\n|(?>/\*.*?\*/))*(?:select|with)\b", re.IGNORECASE | re.DOTALL)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
# El aviso que el prompt obliga a dar cuando no hay documentos no cuenta como reconocerlo.
_NO_DOCUMENTS = re.compile(
    r"no (?:se )?(?:han? )?(?:encontr|hall)\w+ [^.,;:\n]*document(?:os|ación)[^.,;:\n]*"
    r"|no (?:project )?document(?:s|ation) (?:(?:were|was|has been|have been) )?found[^.,;:\n]*"
    r"|(?:cannot|can't|could not|couldn't|did not|didn't) find (?:any )?(?:project )?document\w*"
    r"|there(?: is|'s| are) no project document\w*[^.,;:\n]*"
    r"|no hay (?:ning[uú]na? )?document(?:os?|ación)(?: disponible)? del proyecto",
    re.IGNORECASE)
# ponytail: lista de expresiones, no entiende la respuesta; el texto queda guardado para
# revisarlo a mano. Si falla a menudo, pedir al modelo una frase fija o usar un juez.
_IGNORANCE = re.compile(
    r"no (?:la |lo )?(?:conozco|sé\b|tengo (?:información|constancia|conocimiento|datos)"
    r"|dispongo|encuentro|puedo (?:confirmar|saber|determinar|garantizar)|estoy segur"
    r"|hay (?:información|documentación|ning[uú]na?\b|constancia)|existe|reconozco|forma parte"
    r"|(?:es|parece)(?: ser)? (?:una? )?\w* ?(?:estándar|conocid|oficial|real)"
    r"|(?:está|aparece|figura|se menciona|se describe|se documenta|lo (?:explican|cubren)))"
    r"|no (?:contienen?|incluyen?|mencionan?|explican?|documentan?)\b|no puedo responder"
    r"|desconozco|sin información|there(?: is|'s) no (?!need)|not a valid"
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
    """El bloque de código de la respuesta que hay que probar: el último que responde.

    Antes de la solución suelen ir el código de partida o pasos intermedios; detrás, ejemplos
    de uso o resultados, que no definen lo pedido ni son consultas.
    """
    sql = question["archivo"].endswith(".sql")
    accepted = ("", "sql", "sqlite") if sql else ("", "python", "py", "python3")
    blocks = [textwrap.dedent(code) for language, code in _FENCE.findall(answer)
              if language.lower() in accepted]
    answers = _QUERY if sql else re.compile(
        rf"^(?:async )?(?:def|class) {question['define']}\b", re.MULTILINE)
    # Si ninguno responde se prueba el último, que fallará diciendo por qué.
    matching = [b for b in blocks if answers.search(b)] or blocks
    return matching[-1] if matching else None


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


def fingerprint(question: dict, generator) -> str:
    """Cambia si cambia lo que se le envía al modelo: solo entonces hay que volver a preguntar.

    Se calcula sobre el prompt ya montado, así que recoge instrucciones, límites, fragmentos
    recuperados y cualquier pieza que se le añada.
    """
    try:
        parts = generator.prepare(question_text(question), Mode.PROGRAMMER)
        sent = [parts.messages, parts.max_new_tokens]
    except PromptTooLongError as exc:
        sent = str(exc)
    return hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()[:16]


def grade(question: dict, answer: str) -> dict:
    """El veredicto sobre una respuesta: se puede repetir sin volver a preguntar al modelo."""
    language = detect_language(question_text(question))
    verdict = {"idioma_correcto": speaks(answer, language)}
    if question["categoria"] == UNANSWERABLE:
        return {**verdict, "acierto": admits_ignorance(answer), "detalle": ""}
    code = extract_code(question, answer)
    check = check_code(question, code) if code else CheckResult(False, "sin bloque de código")
    return {**verdict, "acierto": check.ok, "detalle": check.detail}


def evaluate(question: dict, generator) -> dict:
    """Pregunta al RAGGenerator y comprueba la respuesta; el resultado es serializable."""
    text = question_text(question)
    entry = {"respuesta": "", "cortada": False, "citas_validas": 0, "citas_invalidas": 0,
             "fuentes": [], "idioma_correcto": False}
    start = time.perf_counter()
    try:
        result = generator.answer(text, Mode.PROGRAMMER)
    except PromptTooLongError as exc:
        return {**entry, "acierto": False, "detalle": str(exc), "segundos": None}
    entry.update(
        segundos=round(time.perf_counter() - start, 2),
        respuesta=result.answer,
        cortada=generator.llm.truncated,
        citas_validas=len(result.cited_refs),
        citas_invalidas=len(result.invalid_refs),
        fuentes=[source["source"] for source in result.sources],
    )
    return {**entry, **grade(question, result.answer)}


def run_evaluation(questions: list[dict], generators: dict, run: dict, path: Path,
                   on_progress: Callable[[str], None] = lambda line: None) -> None:
    """Responde lo que falte en `run` y lo guarda tras cada respuesta.

    `generators` es {condición: RAGGenerator}. Una respuesta guardada vale mientras no cambie
    su huella (ver `fingerprint`); su veredicto se calcula de nuevo por si ha cambiado la forma
    de corregir.
    """
    pending, outdated, regraded = [], 0, 0
    for question in questions:
        for condition, generator in generators.items():
            saved = run["respuestas"].get(f"{question['id']}|{condition}")
            current = fingerprint(question, generator)
            if not saved or saved.get("huella") != current:
                pending.append((question, condition, generator, current))
                outdated += bool(saved)
            elif saved["segundos"] is not None:       # las que no cupieron no tienen respuesta
                verdict = grade(question, saved["respuesta"])
                regraded += verdict["acierto"] != saved["acierto"]
                saved.update(verdict)
    save_run(run, path)
    if regraded:
        on_progress(f"Al volver a corregir lo guardado han cambiado {regraded} veredictos.")
    if outdated:
        on_progress(f"Aviso: {outdated} respuestas guardadas ya no valen (ha cambiado el prompt, "
                    "los manuales o las preguntas) y se van a sustituir.")
    for number, (question, condition, generator, current) in enumerate(pending, 1):
        entry = evaluate(question, generator)
        run["respuestas"][f"{question['id']}|{condition}"] = {
            **entry, "huella": current, "fecha": datetime.now().isoformat(timespec="seconds")}
        save_run(run, path)
        seconds = "no cabe en el límite" if entry["segundos"] is None else f"{entry['segundos']:.1f} s"
        on_progress(f"[{number}/{len(pending)}] {question['id']} {CONDITIONS[condition].lower()}: "
                    f"{'acierto' if entry['acierto'] else 'fallo'} ({seconds})")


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

    def seconds(entries: list) -> list[float]:
        return [e["segundos"] for _, e in entries if e["segundos"] is not None]

    settings = run["ajustes"]
    version = f", versión {settings['version'][:12]}" if settings.get("version") else ""
    dates = sorted(e["fecha"] for entries in columns.values() for _, e in entries)
    lines = [
        "# Medición con preguntas de programación", "",
        f"- Modelo: {settings['modelo']}{version} (motor {settings['motor']}), temperatura 0",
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
            lambda es: f"{sum(seconds(es)) / len(seconds(es)):.1f}" if seconds(es) else "-"),
        row("Minutos en total", lambda es: f"{sum(seconds(es)) / 60:.1f}"),
        row("No caben en el límite (cuentan como fallo)",
            lambda es: str(len(es) - len(seconds(es)))),
        row("Respuestas cortadas", share("cortada")),
        row("Respuestas con alguna cita válida", share("citas_validas")),
        row("Citas válidas", lambda es: str(sum(e["citas_validas"] for _, e in es))),
        row("Citas inválidas", lambda es: str(sum(e["citas_invalidas"] for _, e in es))),
        row("En el idioma de la pregunta", share("idioma_correcto")),
    ]
    return "\n".join(lines) + "\n"
