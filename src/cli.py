"""Pregunta a tus manuales indexados y a tu proyecto desde la terminal."""
import argparse
import sys
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Iterator

from src.embeddings.vector_store import VectorStore
from src.generation.base import GenerationConfig, GenerationResult, Mode
from src.index_access import DEFAULT_INDEX_DIR, NoManualsError, open_index
from src.project import ProjectRetriever
from src.retrieval.base import RetrievalResult
from src.retrieval.hybrid import HybridRetriever

MODES = {"consultor": Mode.CONSULTANT, "programador": Mode.PROGRAMMER}


def main(argv: list[str] | None = None) -> None:
    # Redirigida, Windows escribe en cp1252, que no admite todo lo que puede contestar el modelo.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = _parse_args(argv)
    question = " ".join(args.pregunta).strip()
    if not question:
        sys.exit("Error: la pregunta está vacía.")
    try:
        _run(question, args)
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        sys.exit("Cancelado.")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="preguntar", description=__doc__)
    parser.add_argument("pregunta", nargs="+", help="lo que quieres saber")
    parser.add_argument("--modo", choices=MODES, default="consultor",
                        help="consultor explica y orienta (por defecto); programador escribe el código")
    parser.add_argument("--proyecto", type=Path, nargs="?", const=Path("."), metavar="CARPETA",
                        help="preguntar por el código de esa carpeta (sin indicarla, la actual)")
    parser.add_argument("--archivo", type=Path,
                        help="archivo del proyecto sobre el que preguntas (implica --proyecto)")
    parser.add_argument("--fragmentos", action="store_true",
                        help="enseñar lo que encuentra la búsqueda, sin usar el modelo")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR,
                        help="carpeta del índice (por defecto, la del proyecto)")
    return parser.parse_args(argv)


def _run(question: str, args: argparse.Namespace) -> None:
    project = None
    if args.proyecto or args.archivo:
        project = ProjectRetriever(args.proyecto or Path("."), args.archivo)
    try:
        store = open_index(args.index_dir)
    except NoManualsError as exc:
        if not project:
            raise
        print(f"Aviso: respondo sin manuales. {exc}", file=sys.stderr)
        store = None
    try:
        manuals = _manuals_retriever(store) if store else None
        if project:
            project.manuals = manuals
        retriever = project or manuals
        if args.fragmentos:
            results = retriever.search_hybrid(question, limit=GenerationConfig.max_rag_chunks)
            _print_notices(project)
            _print_fragments(results, with_origin=bool(project))
        else:
            _print_answer(retriever, question, MODES[args.modo], project)
    finally:
        if store:
            store.close()


def _manuals_retriever(store: VectorStore) -> HybridRetriever:
    # Aquí y no arriba: carga torch, que tarda, y los errores del índice salen al momento.
    from transformers.utils.logging import disable_progress_bar

    from src.embeddings.embedder import Embedder

    disable_progress_bar()  # la barra de carga del modelo se mezcla con la respuesta
    return HybridRetriever(Embedder(), store)


def _print_notices(project: ProjectRetriever | None) -> None:
    for notice in project.notices if project else []:
        print(f"Aviso: {notice}", file=sys.stderr)


def _warn_if_file_left_out(project: ProjectRetriever | None, result: GenerationResult) -> None:
    if project and project.requested and not any(
            c.origin == "project" and c.source == project.requested for c in result.context_chunks):
        print(f"Aviso: {project.requested} no ha cabido en lo que lee el modelo y la respuesta "
              "no lo tiene en cuenta. Sube `contexto` en la configuración.", file=sys.stderr)


def _print_answer(retriever: HybridRetriever | ProjectRetriever, question: str, mode: Mode,
                  project: ProjectRetriever | None) -> None:
    # Solo aquí: enseñar fragmentos no debe cargar nada del generador.
    from src.generation.engine import load_generator
    from src.generation.pipeline import RAGGenerator

    llm, counter, config = load_generator()
    generator = RAGGenerator(retriever, _InterruptibleLLM(llm), counter, config)
    answering = False
    try:
        for kind, value in generator.answer_stream(question, mode):
            if kind == "token":
                if not answering:  # la búsqueda ya está hecha: se avisa antes de la respuesta
                    _print_notices(project)
                print(value, end="", flush=True)
                answering = True
            else:
                _print_sources(value, with_origin=bool(project))
                _warn_if_file_left_out(project, value)
    except BaseException:
        if answering:
            print(flush=True)  # el aviso del error no debe quedar pegado a la respuesta
        raise


class _InterruptibleLLM:
    """El generador, sin que esperar al modelo impida cancelar con Ctrl+C."""

    def __init__(self, llm):
        self.llm = llm

    def generate_stream(self, messages: list[dict], **options) -> Iterator[str]:
        return _read_in_background(self.llm.generate_stream(messages, **options))


def _read_in_background(pieces: Iterator[str]) -> Iterator[str]:
    # En Windows, Ctrl+C no se atiende mientras el hilo principal espera datos de la red.
    received: Queue = Queue()

    def read() -> None:
        try:
            for piece in pieces:
                received.put((piece, None))
            received.put((None, None))
        except BaseException as exc:
            received.put((None, exc))

    Thread(target=read, daemon=True).start()
    while True:
        try:
            piece, error = received.get(timeout=0.2)  # sin plazo tampoco atendería Ctrl+C
        except Empty:
            continue
        if error:
            raise error
        if piece is None:
            return
        yield piece


def _print_sources(result: GenerationResult, with_origin: bool) -> None:
    print("\n")
    if not result.sources:
        print("Aviso: la respuesta no cita ninguna fuente; compruébala antes de fiarte.")
        return
    print("Fuentes:")
    for source in result.sources:
        print(f"[{source['ref']}] {_location(source, with_origin)}")


def _print_fragments(results: list[RetrievalResult], with_origin: bool) -> None:
    for number, result in enumerate(results, start=1):
        print(f"[{number}] {_location(result.payload, with_origin)}")
        print(result.content.rstrip(), end="\n\n")


def _location(source: dict, with_origin: bool) -> str:
    start, end = source.get("start_line"), source.get("end_line")
    lines = "" if start is None or end is None else f", líneas {start}-{end}"
    origin = ""
    if with_origin:
        origin = "proyecto: " if source.get("origin") == "project" else "manual: "
    return f"{origin}{source['source']}{lines}"


if __name__ == "__main__":
    main()
