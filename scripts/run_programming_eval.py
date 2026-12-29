"""Mide el modelo configurado con preguntas estándar de programación.

AVISO: ejecuta en este ordenador el código que genera el modelo (ver src/evaluation/sandbox.py).

Uso:
    uv run python -m scripts.run_programming_eval --index-dir data/indexes/qdrant_db
    uv run python -m scripts.run_programming_eval                      # solo sin manuales
    uv run python -m scripts.run_programming_eval --ids py-01 sql-01   # unas pocas preguntas

Si se interrumpe, la misma orden continúa donde se quedó. Para repetir desde cero, borra el
.json del resultado.
"""
import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

from src.evaluation import programming
from src.generation.base import Mode
from src.generation.engine import load_generator
from src.generation.pipeline import RAGGenerator
from src.generation.prompts import build_system_prompt
from src.model_paths import generator_engine

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


class NoManuals:
    """Recuperador de una biblioteca vacía: el asistente responde sin documentos."""

    def search_hybrid(self, query, **kwargs):
        return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Medición con preguntas de programación.")
    parser.add_argument("--index-dir", help="Índice con los manuales. Sin él no se mide «con manuales».")
    parser.add_argument("--collection", default="rag_collection")
    parser.add_argument("--out-dir", default="tests/eval/results")
    parser.add_argument("--ids", nargs="+", help="Solo estas preguntas.")
    return parser.parse_args()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:8]


def open_manuals(index_dir: str, collection: str):
    """(recuperador, huella, descripción, almacén que hay que cerrar) del índice de manuales."""
    # Qdrant crearía uno vacío en cualquier carpeta: se comprueba antes de abrir.
    if not (Path(index_dir) / "meta.json").is_file():
        raise SystemExit(f"No hay ningún índice en {index_dir}. Créalo con scripts.ingest o "
                         "quita --index-dir para medir solo sin manuales.")
    from src.embeddings.embedder import Embedder
    from src.embeddings.vector_store import VectorStore
    from src.retrieval.hybrid import HybridRetriever

    store = VectorStore(collection_name=collection, persist_dir=index_dir)
    documents = store.list_documents()
    if not documents:
        store.close()
        raise SystemExit(f"El índice de {index_dir} no tiene nada en la colección '{collection}'.")
    description = f"{index_dir} ({len(documents)} documentos, {store.count()} fragmentos)"
    return HybridRetriever(Embedder(), store), _digest(documents), description, store


def main() -> None:
    args = parse_args()
    questions = programming.load_questions()
    unknown = set(args.ids or ()) - {q["id"] for q in questions}
    if unknown:
        raise SystemExit(f"No existen las preguntas: {', '.join(sorted(unknown))}")

    llm, counter, config = load_generator()
    settings = {"modelo": llm.model_name, "motor": generator_engine(),
                "contexto": config.max_context_tokens, "respuesta": config.max_new_tokens}
    # Cambiar el modelo, los límites, el prompt o las preguntas empieza otra medición.
    key = _digest([settings, build_system_prompt(Mode.PROGRAMMER), questions])
    name = re.sub(r"[^\w.-]+", "-", llm.model_name)
    path = Path(args.out_dir) / f"programacion_{name}_{key}.json"

    run = {"ajustes": settings, "manuales": "", "respuestas": {}}
    if path.is_file():
        run = json.loads(path.read_text(encoding="utf-8"))
        print(f"Se continúa la medición guardada en {path}")

    generators = {"sin": (RAGGenerator(NoManuals(), llm, counter, config), None)}
    store = None
    if args.index_dir:
        retriever, index, run["manuales"], store = open_manuals(args.index_dir, args.collection)
        generators["con"] = (RAGGenerator(retriever, llm, counter, config), index)
    else:
        run["manuales"] = "no se indicó ningún índice (--index-dir): «con manuales» no está medido"
        print(f"Aviso: {run['manuales']}.")

    print("Aviso: se va a ejecutar en este ordenador el código que genere el modelo.")
    chosen = [q for q in questions if not args.ids or q["id"] in args.ids]
    try:
        programming.run_evaluation(chosen, generators, run, path, on_progress=print)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrumpida. Repite la misma orden para continuar.")
    except RuntimeError as exc:
        raise SystemExit(f"{exc}\nLo respondido está guardado: repite la orden para continuar.")
    finally:
        if store:
            store.close()

    report = programming.build_report(chosen, run, generators)
    path.with_suffix(".md").write_text(report, encoding="utf-8")
    print(f"\n{report}\nDetalle de cada respuesta: {path}\nInforme: {path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
