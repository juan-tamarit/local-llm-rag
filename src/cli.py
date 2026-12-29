"""Pregunta a tus documentos indexados desde la terminal."""
import argparse
import sys
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Iterator

from src.generation.base import GenerationConfig, GenerationResult, Mode
from src.index_access import DEFAULT_INDEX_DIR, open_index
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
    parser.add_argument("--fragmentos", action="store_true",
                        help="enseñar lo que encuentra la búsqueda, sin usar el modelo")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR,
                        help="carpeta del índice (por defecto, la del proyecto)")
    return parser.parse_args(argv)


def _run(question: str, args: argparse.Namespace) -> None:
    store = open_index(args.index_dir)
    try:
        # Aquí y no arriba: carga torch, que tarda, y los errores del índice salen al momento.
        from transformers.utils.logging import disable_progress_bar

        from src.embeddings.embedder import Embedder

        disable_progress_bar()  # la barra de carga del modelo se mezcla con la respuesta
        retriever = HybridRetriever(Embedder(), store)
        if args.fragmentos:
            _print_fragments(retriever.search_hybrid(question, limit=GenerationConfig.max_rag_chunks))
        else:
            _print_answer(retriever, question, MODES[args.modo])
    finally:
        store.close()


def _print_answer(retriever: HybridRetriever, question: str, mode: Mode) -> None:
    # Solo aquí: enseñar fragmentos no debe cargar nada del generador.
    from src.generation.engine import load_generator
    from src.generation.pipeline import RAGGenerator

    llm, counter, config = load_generator()
    generator = RAGGenerator(retriever, _InterruptibleLLM(llm), counter, config)
    answering = False
    try:
        for kind, value in generator.answer_stream(question, mode):
            if kind == "token":
                print(value, end="", flush=True)
                answering = True
            else:
                _print_sources(value)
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


def _print_sources(result: GenerationResult) -> None:
    print("\n")
    if not result.sources:
        print("Aviso: la respuesta no cita ninguna fuente; compruébala antes de fiarte.")
        return
    print("Fuentes:")
    for source in result.sources:
        print(f"[{source['ref']}] {_location(source)}")


def _print_fragments(results: list[RetrievalResult]) -> None:
    for number, result in enumerate(results, start=1):
        print(f"[{number}] {_location(result.payload)}")
        print(result.content.rstrip(), end="\n\n")


def _location(source: dict) -> str:
    start, end = source.get("start_line"), source.get("end_line")
    lines = "" if start is None or end is None else f", líneas {start}-{end}"
    return f"{source['source']}{lines}"


if __name__ == "__main__":
    main()
