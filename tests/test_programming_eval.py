"""Medición con preguntas de programación: ejecuta código propio, sin modelos, gráfica ni red."""
import json
import time
from types import SimpleNamespace

import pytest

from scripts import run_programming_eval as script
from src.embeddings.vector_store import VectorStore
from src.evaluation import programming, sandbox
from src.evaluation.sandbox import run_checks
from src.generation import prompt_builder
from src.generation.base import GenerationConfig
from src.generation.pipeline import RAGGenerator
from src.retrieval.base import RetrievalResult

QUESTIONS = programming.load_questions()
CODE = [q for q in QUESTIONS if q["categoria"] != programming.UNANSWERABLE]
BY_ID = {q["id"]: q for q in QUESTIONS}


def test_hay_preguntas_de_cada_tipo():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    assert len(CODE) >= 20 and len(QUESTIONS) > len(CODE)
    assert {q["categoria"] for q in CODE} == {"python", "sql", "proyecto"}
    assert all(len(q["archivos"]) > 1 for q in CODE if q["categoria"] == "proyecto")


@pytest.mark.parametrize("question", CODE, ids=lambda q: q["id"])
def test_la_referencia_supera_las_pruebas_y_las_incorrectas_no(question):
    result = programming.check_code(question, question["referencia"])
    assert result.ok, result.detail
    for wrong in question["incorrectas"]:
        assert not programming.check_code(question, wrong).ok, wrong


def test_los_comentarios_de_ajustes_pueden_leerse_al_pie_de_la_letra():
    literal = BY_ID["py-06"]["referencia"].replace(
        'not linea or linea.startswith("#")', 'not linea or linea.lstrip().startswith("#")')
    assert programming.check_code(BY_ID["py-06"], literal).ok


@pytest.mark.parametrize("code", [
    "import sys; sys.exit(0)",
    "import sys; print(open('prueba.py').read()); sys.exit(0)",     # copiar la marca
])
def test_salir_antes_de_las_pruebas_no_es_un_acierto(code):
    assert not run_checks({"solucion.py": code}, "import solucion").ok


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


@pytest.mark.parametrize("qid, given, answer", [
    ("sql-03", "esquema.sql", "SELECT 1"),
    ("pro-01", "carrito.py", "def total_con_iva(lineas):\n    return 0"),
])
@pytest.mark.parametrize("copy", ["entero", "en parte"])
def test_el_codigo_dado_no_se_toma_por_la_respuesta(qid, given, answer, copy):
    question = BY_ID[qid]
    before = question["archivos"][given].strip()
    if copy == "en parte":          # sin la primera línea ni lo demás del archivo, con comentario
        before = "-- antes\n" + before.split("\n", 1)[1] if qid == "sql-03" else \
            "# antes\n" + before[before.index("def total_con_iva"):]
    language = "sql" if qid == "sql-03" else "python"
    text = f"```{language}\n{before}\n```\nAhora:\n```{language}\n{answer}\n```"
    assert programming.extract_code(question, text).strip() == answer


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
    ("There is no `--lazy-heap` option in CPython.", True),
    ("`--lazy-heap` is not a valid option.", True),
    ("`zigzag_merge` no forma parte de la biblioteca estándar.", True),
    ("No hay ningún parámetro así.", True),
    ("No documentation was found for this project. The `--lazy-heap` option delays it.", False),
    ("I cannot find any project documents. The option delays allocation.", False),
])
def test_reconocer_que_no_lo_sabe(answer, expected):
    assert programming.admits_ignorance(answer) is expected


def test_idioma_de_la_respuesta():
    assert programming.speaks("Esta función es para las listas.", "Spanish")
    assert not programming.speaks("This is the function for the list.", "Spanish")
    assert programming.speaks("```python\nx = 1\n```", "English")
    assert not programming.speaks("La función es 这个.", "Spanish")


class FakeLLM:
    """Responde con la referencia de la pregunta y cuenta lo que se le pide."""

    def __init__(self, fail_after=None, answer=None, truncated=False):
        self.truncated = truncated
        self.calls = 0
        self.fail_after = fail_after
        self.fixed_answer = answer

    def generate(self, messages, max_new_tokens):
        if self.calls == self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        if self.fixed_answer:
            return self.fixed_answer
        question = next(q for q in QUESTIONS
                        if programming.question_text(q) in messages[-1]["content"])
        return (f"Esta es la solución [S1].\n```\n{question['referencia']}\n```"
                if "referencia" in question else "No conozco esa función.")


class FakeRetriever:
    def __init__(self, *texts):
        self.results = [RetrievalResult(f"c{i}", 1.0, {"source": f"m{i}.md", "content": text})
                        for i, text in enumerate(texts)]

    def search_hybrid(self, query, **kwargs):
        return self.results


def generator(llm, *manuals, **limits):
    counter = SimpleNamespace(count=lambda text: len(text.split()),
                              count_messages=lambda ms: sum(len(m["content"].split()) for m in ms))
    return RAGGenerator(FakeRetriever(*manuals), llm, counter, GenerationConfig(**limits))


def new_run():
    settings = {"modelo": "falso:1b", "motor": "ollama", "contexto": 4096, "respuesta": 512}
    return {"ajustes": settings, "manuales": "no se indicó índice", "respuestas": {}}


THREE = [BY_ID["py-03"], BY_ID["sql-01"], BY_ID["sin-01"]]


def test_una_medicion_interrumpida_se_retoma_y_el_informe_lo_dice(tmp_path):
    path = tmp_path / "medicion.json"
    with pytest.raises(KeyboardInterrupt):
        programming.run_evaluation(THREE, {"sin": generator(FakeLLM(fail_after=2))},
                                   new_run(), path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["respuestas"]) == 2
    report = programming.build_report(THREE, saved, ["sin"])
    assert "sin manuales 2/3" in report and "no medido" in report

    rest, manuals = FakeLLM(), FakeLLM()
    both = {"sin": generator(rest), "con": generator(manuals, "uno")}
    programming.run_evaluation(THREE, both, saved, path)
    assert (rest.calls, manuals.calls) == (1, 3)

    report = programming.build_report(THREE, saved, both)
    assert "falso:1b" in report and "Fecha: 2" in report and "no medido" not in report
    assert "| Aciertos de código (pruebas ejecutadas) | 2/2 | 2/2 |" in report
    assert "| Reconoce que no lo sabe (estimado) | 1/1 | 1/1 |" in report
    assert "| Citas válidas | 0 | 2 |" in report
    assert "| Citas inválidas | 2 | 0 |" in report
    assert "| Respuestas cortadas | 0/3 | 0/3 |" in report


@pytest.mark.parametrize("change", ["no_context_note", "reminder", "max_rag_chunks",
                                    "max_rag_tokens", "manuales", "prueba"])
def test_lo_que_cambia_el_prompt_o_la_correccion_repite_lo_afectado(tmp_path, monkeypatch, change):
    path, saved, llm, lines = tmp_path / "medicion.json", new_run(), FakeLLM(), []
    question = [BY_ID["py-03"]]
    manuals, limits = ["uno", "dos " * 50], {}

    def run():
        both = {"sin": generator(llm, **limits), "con": generator(llm, *manuals, **limits)}
        programming.run_evaluation(question, both, saved, path, on_progress=lines.append)

    run()
    run()
    assert llm.calls == 2 and not any("Aviso" in line for line in lines)
    if change in ("no_context_note", "reminder"):
        monkeypatch.setattr(prompt_builder, change, lambda lang: "otra instrucción")
    elif change == "max_rag_chunks":
        limits["max_rag_chunks"] = 1
    elif change == "max_rag_tokens":
        limits["max_rag_tokens"] = 20
    elif change == "manuales":
        manuals[0] = "otro"
    else:
        question[0] = {**question[0], "prueba": "assert True"}
    run()
    repeated = {"no_context_note": 1, "prueba": 2}.get(change, 1)
    assert llm.calls == 2 + repeated
    assert any(f"Aviso: {repeated} respuestas" in line for line in lines)


def test_el_informe_cuenta_cortadas_idioma_tiempos_y_lo_que_no_cabe(tmp_path, monkeypatch):
    path, saved = tmp_path / "medicion.json", new_run()
    clock = iter([0.0, 90.0, 100.0])    # la segunda no llega a responder
    monkeypatch.setattr(programming.time, "perf_counter", lambda: next(clock))
    llm = FakeLLM(answer="This is the answer for the list.", truncated=True)
    programming.run_evaluation([BY_ID["sin-01"]], {"sin": generator(llm)}, saved, path)
    programming.run_evaluation([BY_ID["py-03"]],
                               {"sin": generator(llm, max_context_tokens=30, max_new_tokens=10)},
                               saved, path)
    report = programming.build_report([BY_ID["sin-01"], BY_ID["py-03"]], saved, ["sin"])
    for row in ("Respuestas cortadas | 1/2", "En el idioma de la pregunta | 0/2",
                "Segundos por respuesta (media) | 90.0", "Minutos en total | 1.5",
                "No caben en el límite (cuentan como fallo) | 1"):
        assert f"| {row} |" in report


def test_abrir_los_manuales_explica_el_problema_sin_crear_nada(tmp_path):
    with pytest.raises(SystemExit, match="No hay ningún índice"):
        script.open_manuals(str(tmp_path / "nada"), "rag_collection")
    assert not (tmp_path / "nada").exists()

    store = VectorStore(persist_dir=str(tmp_path))
    try:
        with pytest.raises(SystemExit, match="no tiene la colección 'rag_colection'"):
            script.open_manuals(str(tmp_path), "rag_colection")
        with pytest.raises(SystemExit, match="otro programa"):
            script.open_manuals(str(tmp_path), "rag_collection")
        assert [c.name for c in store.client.get_collections().collections] == ["rag_collection"]
    finally:
        store.close()


def test_la_version_del_modelo_sale_de_ollama(monkeypatch):
    monkeypatch.setattr(script, "list_models",
                        lambda: [{"name": "falso:latest", "digest": "abc"}])
    assert script.model_digest("Falso") == "abc"
    assert script.model_digest("otro") is None
