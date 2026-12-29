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
from src.generation.engine import load_generator
from src.generation.pipeline import RAGGenerator
from src.generation.ollama import list_models
from src.model_choice import is_same_model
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
    """(recuperador, descripción, almacén que hay que cerrar) del índice de manuales."""
    # Qdrant crearía el índice o la colección que no existan: se comprueba antes de abrir.
    meta = Path(index_dir) / "meta.json"
    if not meta.is_file():
        raise SystemExit(f"No hay ningún índice en {index_dir}. Créalo con scripts.ingest o "
                         "quita --index-dir para medir solo sin manuales.")
    collections = json.loads(meta.read_text(encoding="utf-8"))["collections"]
    if collection not in collections:
        raise SystemExit(f"El índice de {index_dir} no tiene la colección '{collection}'. "
                         f"Tiene: {', '.join(collections) or 'ninguna'}.")
    from src.embeddings.vector_store import VectorStore

    try:
        store = VectorStore(collection_name=collection, persist_dir=index_dir)
    except RuntimeError as exc:
        raise SystemExit(f"No se puede abrir el índice de {index_dir}. Si lo tiene abierto otro "
                         f"programa, ciérralo y repite la orden.\nDetalle: {exc}")
    documents = store.list_documents()
    if not documents:
        store.close()
        raise SystemExit(f"El índice de {index_dir} no tiene nada en la colección '{collection}'.")
    description = f"{index_dir} ({len(documents)} documentos, {store.count()} fragmentos)"
    from src.embeddings.embedder import Embedder
    from src.retrieval.hybrid import HybridRetriever

    return HybridRetriever(Embedder(), store), description, store


def model_digest(model_name: str) -> str | None:
    """La versión del modelo en Ollama: una misma etiqueta puede actualizarse."""
    return next((m.get("digest") for m in list_models()
                 if is_same_model(m["name"], model_name)), None)


def main() -> None:
    args = parse_args()
    questions = programming.load_questions()
    unknown = set(args.ids or ()) - {q["id"] for q in questions}
    if unknown:
        raise SystemExit(f"No existen las preguntas: {', '.join(sorted(unknown))}")

    llm, counter, config = load_generator()
    engine = generator_engine()
    settings = {"modelo": llm.model_name, "motor": engine,
                "contexto": config.max_context_tokens, "respuesta": config.max_new_tokens}
    if engine == "ollama":
        try:
            settings["version"] = model_digest(llm.model_name)
        except RuntimeError as exc:
            raise SystemExit(str(exc))
    # Cada modelo y cada límite tienen su archivo; lo demás se comprueba respuesta a respuesta.
    name = re.sub(r"[^\w.-]+", "-", llm.model_name)
    path = Path(args.out_dir) / f"programacion_{name}_{_digest(settings)}.json"

    run = {"ajustes": settings, "manuales": "", "respuestas": {}}
    if path.is_file():
        run = json.loads(path.read_text(encoding="utf-8"))
        print(f"Se continúa la medición guardada en {path}")

    generators = {"sin": RAGGenerator(NoManuals(), llm, counter, config)}
    store = None
    if args.index_dir:
        retriever, run["manuales"], store = open_manuals(args.index_dir, args.collection)
        generators["con"] = RAGGenerator(retriever, llm, counter, config)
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
    # Una medición a medias no pisa el informe de la completa.
    suffix = "_parcial" if args.ids else "" if args.index_dir else "_sin_manuales"
    report_path = path.with_name(f"{path.stem}{suffix}.md")
    report_path.write_text(report, encoding="utf-8")
    print(f"\n{report}\nDetalle de cada respuesta: {path}\nInforme: {report_path}")


if __name__ == "__main__":
    main()
