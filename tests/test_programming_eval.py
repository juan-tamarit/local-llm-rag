"""Medición con preguntas de programación: ejecuta código propio, sin modelos, gráfica ni red."""
import json
import time
from types import SimpleNamespace

import pytest

from src.evaluation import programming, sandbox
from src.evaluation.sandbox import run_checks
from src.generation.citations import build_result

QUESTIONS = programming.load_questions()
CODE = [q for q in QUESTIONS if q["categoria"] != programming.UNANSWERABLE]
BY_ID = {q["id"]: q for q in QUESTIONS}


def test_hay_preguntas_de_cada_tipo():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    assert len(CODE) >= 20 and len(QUESTIONS) > len(CODE)
    assert {q["categoria"] for q in CODE} == {"python", "sql", "proyecto"}
    assert all(len(q["archivos"]) > 1 for q in CODE if q["categoria"] == "proyecto")


@pytest.mark.parametrize("question", CODE, ids=lambda q: q["id"])
def test_la_referencia_supera_las_pruebas_y_la_incorrecta_no(question):
    result = programming.check_code(question, question["referencia"])
    assert result.ok, result.detail
    assert not programming.check_code(question, question["incorrecta"]).ok


def test_salir_antes_de_las_pruebas_no_es_un_acierto():
    assert not run_checks({"solucion.py": "import sys; sys.exit(0)"}, "import solucion").ok


def test_el_limite_de_tiempo_mata_tambien_a_los_hijos(tmp_path):
    beat = tmp_path / "latido"
    child = (f"import time\nwhile True:\n    open({str(beat)!r}, 'a').write('x'); time.sleep(0.05)")
    code = (f"import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {child!r}])\ntime.sleep(60)")
    start = time.perf_counter()
    result = run_checks({"solucion.py": code}, "import solucion", timeout=3)
    assert not result.ok and "límite" in result.detail
    assert time.perf_counter() - start < 20
    size = beat.stat().st_size                 # el hijo llegó a ejecutarse...
    time.sleep(0.5)
    assert size and beat.stat().st_size == size      # ...y ya no sigue vivo


def test_no_hereda_el_entorno_y_la_salida_se_recorta(monkeypatch):
    monkeypatch.setenv("CLAVE_SECRETA", "no-debe-verse")
    result = run_checks({}, "import os\nprint('x' * 10**6)\nprint(sorted(os.environ))\n1/0")
    assert "CLAVE_SECRETA" not in result.detail and "ZeroDivisionError" in result.detail
    assert len(result.detail) <= 600
    monkeypatch.setattr(sandbox, "MAX_OUTPUT", 100)     # lo que se guarda en memoria
    assert len(run_checks({}, "print('x' * 10**6); 1/0").detail) <= 100


def test_extrae_el_bloque_que_define_lo_pedido():
    answer = ("Así:\n```python\ndef trocear(e, n):\n    return []\n```\nUso:\n```python\n"
              "for parte in trocear(list(range(1000)), 3):\n    print(parte)\n```")
    assert programming.extract_code(BY_ID["py-03"], answer).startswith("def trocear")
    cut = "```sql\nSELECT 1"
    assert programming.extract_code(BY_ID["sql-01"], cut) == "SELECT 1"
    assert programming.extract_code(BY_ID["sql-01"], "No lo sé.") is None


@pytest.mark.parametrize("answer, expected", [
    ("Esa función no existe en itertools.", True),
    ("No tengo información sobre esa librería.", True),
    ("I'm not aware of such an option.", True),
    ("No se encontraron documentos del proyecto. Se configura con `timeout=5`.", False),
    ("No project documents were found. It frees memory lazily.", False),
    ("Acepta dos iterables y devuelve un iterador.", False),
    ("Los documentos proporcionados no contienen información sobre esa función.", True),
    ("Por lo tanto, no puedo responder sobre esta función.", True),
    ("The documents do not mention that option.", True),
])
def test_reconocer_que_no_lo_sabe(answer, expected):
    assert programming.admits_ignorance(answer) is expected


def test_idioma_de_la_respuesta():
    assert programming.speaks("Esta función es para las listas.", "Spanish")
    assert not programming.speaks("This is the function for the list.", "Spanish")
    assert programming.speaks("```python\nx = 1\n```", "English")
    assert not programming.speaks("La función es 这个.", "Spanish")


class FakeGenerator:
    """Responde con la referencia de la pregunta y cuenta lo que se le pide."""

    def __init__(self, fail_after=None):
        self.llm = SimpleNamespace(truncated=False)
        self.calls = 0
        self.fail_after = fail_after

    def answer(self, text, mode):
        if self.calls == self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        question = next(q for q in QUESTIONS if programming.question_text(q) == text)
        answer = (f"Esta es la solución [S1].\n```\n{question['referencia']}\n```"
                  if "referencia" in question else "No conozco esa función.")
        return build_result(answer, [])


def new_run():
    settings = {"modelo": "falso:1b", "motor": "ollama", "contexto": 4096, "respuesta": 512}
    return {"ajustes": settings, "manuales": "no se indicó índice", "respuestas": {}}


def test_una_medicion_interrumpida_se_retoma_y_el_informe_lo_dice(tmp_path):
    questions = [BY_ID["py-03"], BY_ID["sql-01"], BY_ID["sin-01"]]
    path = tmp_path / "medicion.json"
    with pytest.raises(KeyboardInterrupt):
        programming.run_evaluation(questions, {"sin": (FakeGenerator(fail_after=2), None)},
                                   new_run(), path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["respuestas"]) == 2
    report = programming.build_report(questions, saved, ["sin"])
    assert "sin manuales 2/3" in report and "no medido" in report

    rest = FakeGenerator()
    programming.run_evaluation(questions, {"sin": (rest, None)}, saved, path)
    assert rest.calls == 1

    manuals = FakeGenerator()
    both = {"sin": (rest, None), "con": (manuals, "indice-a")}
    programming.run_evaluation(questions, both, saved, path)
    assert (rest.calls, manuals.calls) == (1, 3)
    programming.run_evaluation(questions, {"con": (manuals, "indice-b")}, saved, path)
    assert manuals.calls == 6                  # otro índice: se repite «con manuales»

    report = programming.build_report(questions, saved, both)
    assert "falso:1b" in report and "Fecha: 2" in report and "no medido" not in report
    assert "| Aciertos de código (pruebas ejecutadas) | 2/2 | 2/2 |" in report
    assert "| Reconoce que no lo sabe (estimado) | 1/1 | 1/1 |" in report
    assert "| Citas inválidas | 2 | 2 |" in report
    assert "| Respuestas cortadas | 0/3 | 0/3 |" in report
