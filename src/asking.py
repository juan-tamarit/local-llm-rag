"""Lo que comparten la terminal y la API al atender una pregunta."""
from src.embeddings.vector_store import VectorStore
from src.generation.base import GenerationResult, Mode
from src.project import ProjectRetriever
from src.retrieval.hybrid import HybridRetriever

MODES = {"consultor": Mode.CONSULTANT, "programador": Mode.PROGRAMMER}
NO_SOURCES_NOTICE = "la respuesta no cita ninguna fuente; compruébala antes de fiarte."
TRUNCATED_NOTICE = ("la respuesta está incompleta: ha llegado al límite de longitud. Sube "
                    "`respuesta` en la configuración.")


def manuals_retriever(store: VectorStore) -> HybridRetriever:
    # Aquí y no arriba: carga torch, que tarda, y los errores del índice salen al momento.
    from transformers.utils.logging import disable_progress_bar

    from src.embeddings.embedder import Embedder

    disable_progress_bar()  # la barra de carga del modelo se mezcla con la respuesta
    return HybridRetriever(Embedder(), store)


def without_manuals_notice(reason: Exception) -> str:
    return f"respondo sin manuales. {reason}"


def file_left_out_notice(project: ProjectRetriever | None, result: GenerationResult) -> str | None:
    """Si el archivo preguntado no ha llegado al modelo, lo que hay que contar."""
    if not project or not project.requested or any(
            c.origin == "project" and c.source == project.requested for c in result.context_chunks):
        return None
    return (f"{project.requested} no ha cabido en lo que lee el modelo y la respuesta "
            "no lo tiene en cuenta. Sube `contexto` en la configuración.")
