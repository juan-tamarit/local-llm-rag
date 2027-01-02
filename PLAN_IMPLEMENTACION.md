# PLAN_IMPLEMENTACION.md

# Plan de implementación

Orden de desarrollo del proyecto Local LLM & RAG. Cada fase indica el
módulo responsable, su ubicación y las tecnologías previstas.

## Fase 0. Preparación del entorno (Completada)

* **Objetivo:** preparar un entorno reproducible, comprobar que el hardware puede ejecutar operaciones de inferencia mediante GPU y definir la arquitectura de modelos viable para el sistema.
* **Ubicación:** raíz del proyecto.
* **Archivos principales:** `pyproject.toml`, `uv.lock`, `.python-version` y `.gitignore`. El entorno virtual se mantiene en `.venv/` y no se versiona.
* **Sistema operativo:** Windows 11.
* **Gestión del entorno:** uv.
* **Tecnologías:** Python 3.11, PyTorch, CUDA, NumPy, Hugging Face Transformers, Accelerate y bitsandbytes.
* **Hardware objetivo:** NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB de VRAM, Compute Capability 8.6.

### Estado

Comprobaciones completadas:

* uv instalado (versión 0.12.7).
* Entorno virtual `.venv/` y archivo `uv.lock` creados.
* PyTorch 2.14.1+cu130 instalado y CUDA 13.0 detectada.
* GPU RTX 3050 Laptop detectada por PyTorch.
* NumPy 2.4.6 instalado.
* bitsandbytes 0.50.2 instalado.
* Operación matricial FP16 ejecutada correctamente en CUDA.
* Capa lineal NF4 ejecutada correctamente en CUDA.
* Transformers y Accelerate instalados.
* Sentence Transformers 6.2.0 instalado.
* Carga e inferencia de `Qwen/Qwen2.5-Coder-1.5B-Instruct` validadas correctamente en la RTX 3050 Laptop mediante cuantización NF4 de 4 bits (con `BitsAndBytesConfig`) y cálculo FP16, sin CPU offloading.
* Generación de código comprobada mediante una prueba de inferencia. Pico de memoria asignada por PyTorch: aproximadamente 1,15 GB (1,13 GB en la prueba aislada).
* Carga e inferencia individuales de `Qwen/Qwen3-Embedding-0.6B` validadas experimentalmente mediante Sentence Transformers, con FP16 y CUDA. Dimensión de salida: 1.024. Pico de memoria asignada por PyTorch: aproximadamente 1,12 GB.
* Carga e inferencia individuales de `Qwen/Qwen3-Reranker-0.6B` validadas experimentalmente mediante Sentence Transformers (CrossEncoder), con FP16 y CUDA. Longitud máxima: 1.024 tokens y batch size 1. Pico de memoria asignada por PyTorch: aproximadamente 1,12 GB.
* **Prueba de límites de contexto y generación completada con éxito (Fase 0 finalizada):**
  - Consumo inicial tras carga: ~1,13 GB de VRAM asignada / 1,18 GB reservada.
  - Contexto de entrada hasta ~22.828 tokens ejecutado dentro de la VRAM física de la GPU (3,58 GB reservados).
  - Contexto de ~45.628 tokens registró una advertencia de Transformers por superar la secuencia máxima nativa (32.768 tokens).
  - Pruebas de generación de hasta 1.024 tokens completadas de forma fluida y estable con VRAM reservada en 1,23 GB.

Desviación experimental y prueba conjunta de VRAM:

* Durante la Fase 0 se realizó una prueba de convivencia simultánea en GPU de los tres modelos de la familia Qwen (`Qwen2.5-Coder-1.5B-Instruct`, `Qwen3-Embedding-0.6B` y `Qwen3-Reranker-0.6B`).
* **Resultados de la prueba conjunta (NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM):**
* Solo generador: ~1,13 GB de memoria asignada.
* Generador + embeddings: ~2,24 GB de memoria asignada.
* Los tres modelos cargados: 3,35–3,37 GB de memoria asignada.
* Memoria reservada por PyTorch al finalizar: ~3,38 GB.
* VRAM libre disponible: prácticamente 0 GB.


* **Conclusión técnica:** Aunque la convivencia es técnicamente posible para ejecuciones de prueba reducidas, no existe margen de VRAM suficiente para trabajar con garantías al aumentar la longitud del contexto, el tamaño de las consultas o la carga operacional de la aplicación.

Decisión de arquitectura definitiva:

* **Generación:** Se mantiene `Qwen/Qwen2.5-Coder-1.5B-Instruct` como único modelo neuronal residente en GPU (cuantizado en NF4 con cálculo FP16).
* **Embeddings:** Se sustituye `Qwen/Qwen3-Embedding-0.6B` por `intfloat/multilingual-e5-small`, ejecutándose inicialmente en CPU para reservar VRAM al generador.
* **Reranking:** Se excluye el modelo de reranking (`Qwen/Qwen3-Reranker-0.6B`) de la implementación inicial para optimizar recursos.

* **Estado de la fase:** FINALIZADA. Todos los límites de VRAM, contexto y generación han sido evaluados y la arquitectura de modelos queda formalmente validada.

## Fase 1. Ingesta documental(Completada)

* **Objetivo:** leer los formatos admitidos y extraer su contenido y estructura.
* **Ubicación:** `src/ingestion/`.
* **Tecnologías:**
  * BeautifulSoup: HTML.
  * markdown-it-py: Markdown.
  * Tree-sitter: código fuente.
  * PyMuPDF: Extracción rápida de PDF
  * python-docx / python-pptx: Extracción de documentos Office (`.docx`, `.pptx`)
  * Descartado:
    * Docling: PDF y documentos Office. Lamentablemente no es compatible con nuestra versión de transformers

* **Estructura de archivos y clases:**
  - `src/ingestion/base.py`: Define el modelo de datos estandarizado (`ExtractedDocument`, `DocumentMetadata`) y la interfaz abstracta lectora (`BaseReader`).
  - `src/ingestion/pipeline.py`: Contiene el orquestador (`IngestionPipeline`) encargado de mapear extensiones de archivo a su lector especializado y procesar documentos o directorios. Desde la Fase 6.0 acepta `base_dir` para calcular `source` y `document_id` relativos.
  - `src/ingestion/pdf_reader.py`: Lector de PDF.
  - `src/ingestion/office_reader.py`: Lector unificado o separado para archivos Office (`.docx` / `.pptx`).
  - `src/ingestion/html_reader.py`: Adaptador especializado para HTML mediante BeautifulSoup.
  - `src/ingestion/markdown_reader.py`: Adaptador especializado para Markdown mediante markdown-it-py.
  - `src/ingestion/code_reader.py`: Adaptador especializado para código fuente mediante Tree-sitter.
  - `src/ingestion/factory.py`: `build_default_pipeline(base_dir)`, registra los lectores de todos los formatos (añadido en la Fase 6.0).
  - Descartado:
    - `src/ingestion/docling_reader.py`: Adaptador especializado para PDF y Office mediante Docling. Por no poder incluir Docling
* **Nota de Adaptación Tecnológica:** Se ha sustituido *Docling* por adaptadores especializados ligeros (`pymupdf`, `python-docx` y `python-pptx`) para garantizar una compatibilidad estricta con Python 3.11, el ecosistema CUDA y los límites de hardware locales sin conflictos de dependencias.

* **Resultado:** Colección de objetos `ExtractedDocument` unificados con metadatos de procedencia, listos para la fase de chunking.
* **Estado de la fase:** FINALIZADA.

## Fase 2. Procesamiento y chunking (Completada)
* **Objetivo:** Normalizar los documentos y generar chunks coherentes con su estructura y tipo de contenido, preservando la trazabilidad de líneas, secciones y metadatos de procedencia.
* **Ubicación:** `src/processing/`
* **Tecnologías:** 
  - **Recursive Text Splitting:** Estrategia recursiva basada en jerarquía de encabezados y delimitadores para prosa y documentación (configurada con tamaño objetivo, límite máximo y solapamiento / *overlap*).
  - **Tree-sitter (`tree-sitter-python`):** Análisis de Árboles de Sintaxis Abstracta (AST) para fragmentar código fuente respetando los límites lógicos de funciones, métodos y clases.
* **Estructura de archivos implementada:**
  - `src/processing/base.py`: Modelo de datos estandarizado (`Chunk`, `ChunkMetadata`) y contrato abstracto (`BaseChunker`).
  - `src/processing/text_splitter.py`: Chunker recursivo para documentación y texto plano con extracción contextual de encabezados.
  - `src/processing/code_splitter.py`: Chunker basado en AST para código fuente en Python.
* **Resultado:** Generación de fragmentos estandarizados y trazables equipados con metadatos de contexto (líneas de inicio/fin, nombres de sección, elementos contenedores y lenguaje), validados mediante la suite de pruebas unitarias (`tests/test_processing.py`).

## Fase 3. Embeddings e indexación (Completada)

* **Objetivo:** generar embeddings de los chunks y almacenarlos junto con sus metadatos en un índice vectorial local y persistente.
* **Ubicación:** `src/embeddings/` y `data/indexes/`.
* **Tecnologías:** `intfloat/multilingual-e5-small` (CPU, FP32), Sentence Transformers 6.2.0, PyTorch y Qdrant en modo local persistente (`qdrant-client` 1.20.0, `urllib3` 2.8.0).
* **Datos:** documentos originales en `data/documents/`; índice persistente en `data/indexes/qdrant_db/` (no se versiona). El constructor de `VectorStore` acepta `collection_name` y `persist_dir`; la Fase 6 usa un segundo índice, `data/indexes/eval_qdrant_db/`, para la evaluación.
* **Estructura de archivos implementada:**
  - `src/embeddings/embedder.py`: `Embedder`. Carga el modelo en CPU, aplica los prefijos `passage:` y `query:`, normaliza los vectores (384 dimensiones), fija `max_seq_length` en 512 tokens, avisa en el log de los fragmentos que se truncarían y expone `count_tokens()`.
  - `src/embeddings/vector_store.py`: `VectorStore` y `chunk_to_payload`. Qdrant local con distancia coseno, `add_chunks` (`upsert` por lotes), `delete_by_document`, `list_documents`, `search` (con filtros por metadatos, mediante `query_points`), `scroll_all` (recorrido de la colección para construir BM25 en la Fase 4), `count` y `close`.
  - `tests/test_embeddings.py`: 8 pruebas unitarias, todas superadas.
* **Decisiones de implementación:**
  - Los puntos usan un UUID determinista (`uuid5`) derivado de `chunk_id`, de modo que reindexar el mismo chunk no duplica puntos.
  - Un chunk sin `chunk_id` se rechaza con un error.
  - El payload se construye a partir del `Chunk` real de `src/processing/base.py`: usa `content` (no `text`), conserva los campos del contrato y añade `format` y `extra_info`.
  - Al abrir una colección existente se comprueba que su dimensión coincida con la del modelo.
  - `close()` libera el bloqueo de la carpeta del índice, necesario en Windows.
* **Pruebas realizadas:** dimensión y normalización de los vectores, efecto de los prefijos, inserción y búsqueda, idempotencia del `upsert`, borrado por documento, filtro por `source`, persistencia tras cerrar y reabrir, y rechazo de chunks sin `chunk_id`.
* **Descartado / sustituido:**
  - `qdrant-client` 1.0.1: era la única versión resoluble, porque no admite el modo local ni `query_points`.
* **Nota de adaptación tecnológica:** el índice de PyTorch `cu130` alojaba una copia antigua de `urllib3` (1.26.13) y uv, por defecto, solo consulta el primer índice que contiene un paquete. Todas las versiones modernas de `qdrant-client` exigen `urllib3>=1.26.14`, por lo que no había solución y se resolvía la 1.0.1. Se ha declarado el índice con `explicit = true`, de modo que solo se usa para `torch`; el resto de paquetes proceden de PyPI. `torch` se mantiene en 2.14.1+cu130 con CUDA operativa.
* **Registrado en la Fase 5 (`scripts/ingest.py`, corpus de prueba de 9 archivos: los tres `.md` del proyecto y 6 archivos de `src/retrieval/`):** 180 chunks indexados, 2 de ellos sobre los 512 tokens del modelo (1,1 %, ambos funciones largas de código que se truncan al embeber) y 7,1 s de embeddings en CPU (unos 40 ms por chunk).
* **Validación de calidad de recuperación:** la primera comparación de `intfloat/multilingual-e5-small` con BM25 y la búsqueda híbrida se hizo en la Fase 6 (línea base provisional sobre un dataset en borrador). Pendiente de registrar los resultados formales tras revisar el dataset.
* **Actualización de la biblioteca:** `scripts/ingest.py` usa `sync_library` (`src/sync.py`): solo procesa los documentos nuevos o cambiados (o troceados con otra versión), borra los que ya no están, omite formatos sin lector y carpetas de entornos, dependencias y cachés, informa de los ilegibles y no vacía el índice sin `--prune`. Cubierto por `tests/test_sync.py`.
* **Resultado:** índice vectorial local consultable y persistente.
* **Estado de la fase:** FINALIZADA.

## Fase 4. Recuperación y fusión (Completada)

* **Objetivo:** recuperar candidatos mediante búsqueda semántica y léxica y combinar los resultados para construir el contexto de generación.
* **Ubicación:** `src/retrieval/`.
* **Tecnologías:** Qdrant (vía `VectorStore`), `rank-bm25` (`BM25Okapi`; versión por registrar, ver `uv.lock`), Reciprocal Rank Fusion (RRF) y NumPy. La capa es Python puro, sin LangChain (aplazado, ver Fase 5 y "Líneas futuras").
* **Entradas de la Fase 3:** `VectorStore.search(query_vector, limit, filters)` para la búsqueda semántica y `VectorStore.scroll_all()` para construir el índice BM25. `Embedder.embed_queries` para vectorizar la consulta.
* **Estructura de archivos y clases implementada:**
  - `src/retrieval/base.py`: `RetrievalResult` (`chunk_id`, `score`, `payload`, `semantic_rank`, `lexical_rank`, `semantic_score`, `lexical_score`). Los rankings empiezan en 1 y valen `None` si el buscador no devolvió el fragmento.
  - `src/retrieval/tokenizer.py`: `tokenize()`, tokenizador de BM25 sensible a código. Pasa a minúsculas, elimina acentos y emite el identificador completo más sus partes (`DatabaseManager` -> `databasemanager`, `database`, `manager`; `get_user_id` -> `get_user_id`, `get`, `user`, `id`).
  - `src/retrieval/bm25_index.py`: `BM25Index`. Se construye con `VectorStore.scroll_all()`, deduplica por `chunk_id` del payload e indexa `content` junto con `parent`, `section` y el nombre del archivo. `search(query, limit, filters)` devuelve `id`, `score` y `payload`, igual que `VectorStore.search`. Los filtros (igualdad por campo del payload) se aplican tras puntuar todo el corpus, y se descartan los resultados con puntuación 0. `refresh()` reconstruye el índice y `ensure_fresh()` lo reconstruye si `count()` difiere del tamaño del corpus en memoria.
  - `src/retrieval/fusion.py`: `reciprocal_rank_fusion(rankings, k=60, weights=None, limit=20)`, función pura sin dependencias del resto del proyecto.
  - `src/retrieval/hybrid.py`: `HybridRetriever`, con `search_semantic`, `search_lexical`, `search_hybrid` y `refresh()`. La consulta se vectoriza una sola vez y el mismo `filters` se aplica a ambos buscadores. Configuración por defecto: 20 resultados por buscador, `k=60`, pesos iguales y 20 resultados fusionados.
  - `tests/test_retrieval.py`: 11 pruebas unitarias (tokenizador, RRF, `BM25Index` y `HybridRetriever` con un almacén y un embedder simulados), todas superadas.
* **Decisiones de implementación:**
  - Los tres modos se exponen por separado para que la Fase 6 pueda compararlos con el mismo código.
  - La deduplicación se hace por `chunk_id` del payload, no por el UUID del punto de Qdrant.
  - El reranking queda fuera: si se incorpora, será una etapa que se aplique sobre la salida de `search_hybrid`.
* **Limitación conocida:** `ensure_fresh()` solo detecta cambios en el número de chunks. Si se borra un documento y se indexa otro con el mismo número de chunks, hay que llamar a `refresh()` de forma explícita tras reindexar.
* **Notas de arquitectura:** el componente de reranking se excluye de la versión inicial; solo se reconsiderará como posible mejora futura condicionada a los resultados obtenidos en la fase de evaluación.
* **Resultado:** fragmentos recuperados y fusionados (`RetrievalResult`) listos para construir el contexto de generación.
* **Estado de la fase:** FINALIZADA.

## Fase 5. Generación y gestión del contexto (Completada)

* **Objetivo:** construir el prompt, incorporar historial y contexto RAG, ejecutar el LLM residente en GPU y validar las referencias documentales.
* **Ubicación:** `src/generation/`, más `src/model_paths.py`, `scripts/` y `models/`.
* **Entrada de la Fase 4:** `HybridRetriever.search_hybrid(query, limit, per_retriever, filters)` devuelve hasta 20 `RetrievalResult` ordenados por RRF; el contexto se construye a partir de su `payload`.
* **Tecnologías:** Qwen2.5-Coder-1.5B-Instruct (único modelo neuronal en GPU, cuantización NF4 y cálculo FP16, sin CPU offloading), Hugging Face Transformers (`TextIteratorStreamer` para el streaming), PyTorch, bitsandbytes y CUDA. La capa es Python puro, sin LangChain.
* **Estructura de archivos y clases implementada:**
  - `src/generation/base.py`: `Mode` (`PROGRAMMER` / `CONSULTANT`), `GenerationConfig`, `ContextChunk`, `Exchange`, `PromptParts` y `GenerationResult`.
  - `src/generation/token_counter.py`: `TokenCounter`. Cuenta con el tokenizador de Qwen (no el de e5) y mide el prompt completo con `apply_chat_template`.
  - `src/generation/language.py`: `detect_language()`, heurística ES/EN sin dependencias (por defecto, español).
  - `src/generation/prompts.py`: `build_system_prompt(mode)`, bloque común más bloque del modo. Texto en inglés; responde en el idioma de la pregunta.
  - `src/generation/context_builder.py`: `format_chunk`, `build_context` y `sanitize`. Los fragmentos se numeran `S1..Sn` de forma contigua, en orden RRF; el que no cabe en el presupuesto se descarta y se prueba el siguiente. `sanitize` neutraliza los delimitadores del prompt (`<context>`, `<question>`, `[DOCUMENT S#]`) y elimina órdenes triviales del tipo "ignora las instrucciones" (con aviso en el log).
  - `src/generation/history.py`: `select_history`. Intercambios completos, de más reciente a más antiguo; se detiene en el primero que no cabe.
  - `src/generation/prompt_builder.py`: `build_prompt`. Ajusta el prompt al presupuesto global con la plantilla real. Sin fragmentos añade un marcador y una nota de "sin documentos"; con fragmentos añade un recordatorio final con el idioma.
  - `src/generation/llm.py`: `LLM`, con `generate()` y `generate_stream()` (hilo y `TextIteratorStreamer`). Determinista por defecto (`temperature=0.0`).
  - `src/generation/ollama.py`: `OllamaLLM`, con la misma interfaz que `LLM`, y `EstimatedTokenCounter`. Es el motor por defecto (`qwen3.5:4b`), añadido después de la Fase 5.
  - `src/generation/engine.py`: `load_generator()`, generador, contador y presupuestos del motor elegido.
  - `src/generation/citations.py`: `extract_refs` (admite `[S1]`, `[S1][S2]` y `[S1, S2]`) y `build_result`, que separa referencias válidas e inválidas y marca `uncited`.
  - `src/generation/pipeline.py`: `RAGGenerator` con `answer()` y `answer_stream()`.
  - `src/model_paths.py`: `generator_engine()` y `generator_model()`, motor y modelo elegidos en `config.toml` o `config.local.toml`; `local_model_path()`, resuelve su carpeta en `models/` y lo descarga si falta.
  - `src/model_choice.py` y `scripts/model.py`: consultar y cambiar el modelo, descargándolo si falta.
  - `scripts/download_models.py`, `scripts/ingest.py`, `scripts/smoke_llm.py` y `scripts/smoke_pipeline.py`.
  - `tests/test_ollama.py` y `tests/test_model_choice.py`: motor Ollama y cambio de modelo, con servidor y descargas simulados.
  - `tests/test_generation.py`: pruebas de la lógica pura, sin GPU (contexto, historial, prompt, citas, saneamiento, marca `uncited`, system prompt, idioma).
* **Parámetros por defecto (`GenerationConfig`):** contexto global 4.096 tokens, RAG 2.500, máximo 5 fragmentos, historial 500 y reserva para la respuesta 512. Todos son experimentales y se ajustarán en la Fase 6.
* **Decisiones de implementación:**
  - Con Transformers los presupuestos son exactos: se miden con el tokenizador del modelo y su plantilla de chat, no con el de e5. Con Ollama son estimados por exceso (`EstimatedTokenCounter`), y Ollama rechaza el prompt que no cabe. El contexto y la respuesta se ajustan con `contexto` y `respuesta` en la configuración.
  - Orden de recorte bajo el presupuesto global: primero el contexto RAG, después el historial; nunca el system prompt ni la pregunta.
  - Si un fragmento no cabe se descarta; el truncamiento estructural (por bloques de código o párrafos) queda como mejora posterior.
  - Lo que se puede decidir en código se decide en código: el caso "sin resultados" lo detecta el constructor del prompt y el idioma se fija con `detect_language`, porque el modelo de 1,5B ignoraba esas reglas cuando solo estaban en el system prompt.
  - Las referencias `S#` son temporales; la lista de fuentes la construye `citations.py` con los fragmentos realmente citados y el modelo no la escribe.
  - El modo (`PROGRAMMER` / `CONSULTANT`) lo elige quien llama; `RAGGenerator` usa `CONSULTANT` por defecto.
  - No se establece umbral de relevancia: la suficiencia del contexto la decide el LLM (§7.3 de `TECH_STACK.md`).
* **Modelos locales (offline):** los modelos se descargan una sola vez a `models/`, al usarlos por primera vez o con `scripts/download_models.py`, y se cargan con `local_files_only=True` desde `llm.py`, `token_counter.py` y `embedder.py`. `models/` no se versiona. Se guardan los pesos originales en FP16, porque la cuantización NF4 se aplica al cargar.
* **Mediciones registradas:**
  - System prompt: 212 tokens (`PROGRAMMER`) y 223 (`CONSULTANT`), medidos con el tokenizador de Qwen (la primera versión, más larga, ocupaba unos 425).
  - Prompts completos de las pruebas de humo: entre 289 y 355 tokens, con 0 o 1 fragmento de contexto (documentos de prueba).
  - VRAM pico asignada durante la generación: unos 1,19-1,20 GB, en línea con la Fase 0.
  - Ingesta del corpus de prueba: ver Fase 3.
* **Pruebas realizadas:** `tests/test_generation.py` (15 pruebas superadas en la última ejecución registrada; después se añadieron las del detector de idioma, recuento por registrar) y pruebas de humo con el modelo real y con el índice real.
* **Limitaciones observadas del modelo de 1,5B (llevadas a la Fase 6):**
  - Citas: en las 4 respuestas de la prueba con el índice real el modelo no citó ningún fragmento (`uncited=True`).
  - Abstención: con fragmentos irrelevantes (pregunta sobre Kubernetes, sin información en el corpus) respondió con conocimiento general sin avisar de que la documentación no lo cubría, y coló un carácter chino en el texto.
  - Copia del contexto: en una de las preguntas reprodujo los fragmentos `[DOCUMENT S#]` en lugar de redactar una respuesta.
  - Idioma: en la prueba sin recordatorio explícito respondió en inglés a preguntas en español; el idioma explícito se añadió después y no se ha medido de forma sistemática.
  - Inyección: una orden dentro de un documento fue obedecida hasta que `sanitize` la eliminó; con el saneamiento la defensa funcionó en el caso probado, y se considera básica, no infalible.
* **Observación sobre recuperación:** para "¿Qué hace HybridRetriever?" el top 5 solo contenía fragmentos de los tres `.md` y ninguno de `hybrid.py`, y la respuesta fue imprecisa. Se medirá en la Fase 6 (consultas por identificador, peso del BM25 y efecto de la longitud de los chunks de código).
* **Deuda técnica detectada:**
  - **Resuelta en la Fase 6.0.** Los cinco lectores guardaban en `source` la ruta absoluta y derivaban `document_id` de `Path.as_uri()`, por lo que las citas mostraban rutas largas de la máquina y, al mover el proyecto, el mismo archivo obtenía otro `document_id` y la reindexación duplicaba chunks. Se corrigió en `IngestionPipeline` con `base_dir` (ver Fase 6).
  - **Resuelta en la Fase 6.0.** `IngestionPipeline` no registraba lectores por defecto (el registro estaba en `build_pipeline()` de `scripts/ingest.py`); ahora lo hace `build_default_pipeline()` en `src/ingestion/factory.py`.
* **Aplazado:** LangChain / LangGraph. No son necesarios por la sencillez del flujo actual (`retrieve -> build_prompt -> generate -> validate`), que exige control directo del presupuesto de tokens. Se reconsideran en fases futuras (ver "Líneas futuras").
* **Nota de adaptación tecnológica:** el generador se carga desde `models/` con `local_files_only=True` para que el proyecto funcione sin internet; `from_pretrained` consultaba Hugging Face en cada arranque.
* **Resultado:** `RAGGenerator` genera respuestas a partir del índice local, con referencias validadas estructuralmente y soporte de streaming para la Fase 7.
* **Estado de la fase:** FINALIZADA.

## Fase 6. Evaluación (En curso)

* **Objetivo:** implementar el conjunto de evaluación y medir Retrieval (semántica, léxica e híbrida), Generation y End-to-End.
* **Ubicación:** `src/evaluation/` (componentes del pipeline de evaluación), `tests/` (pruebas) y `tests/eval/` (corpus congelado, dataset, volcado de chunks y resultados).
* **Tecnologías:** Python y métricas implementadas en el proyecto. Ragas o DeepEval podrán estudiarse como complementos; no se han incorporado.
* **Alcance previsto:**
  - Evaluación comparativa de la recuperación de `intfloat/multilingual-e5-small` frente a la búsqueda léxica e híbrida.
  - Comparación con y sin reranking, solo si en el futuro se decide evaluar un modelo de reranking.
  - Medición de las limitaciones observadas en la Fase 5: citas ausentes, abstención ante contexto irrelevante, copia del contexto, idioma y recuperación por identificadores.
  - Ajuste con los resultados de los parámetros de la Fase 5: reserva de 512 tokens para la respuesta, 500 de historial, 2.500 de contexto RAG y máximo de 5 fragmentos.
  - Experimento previsto, variando solo el modelo: un generador mayor (por ejemplo, un 3B en NF4) si el 1,5B no cita ni se abstiene de forma aceptable. Debe comprobarse antes su encaje en 4 GB de VRAM.
  - Valorar, con datos, un umbral mínimo de relevancia de recuperación que fuerce el caso "sin resultados" (hoy descartado en §7.3 de `TECH_STACK.md`).
* **Subfases y estado:**
  - **6.0 Identificadores estables (hecha; falta confirmar la suite completa).** `src/ingestion/base.py` añade `relative_source()` y `document_id_from_source()`; `IngestionPipeline(base_dir=...)` sobrescribe `source` (ruta relativa con `/`) y `document_id` (`uuid5` de esa ruta); sin `base_dir` conserva el comportamiento anterior. `src/ingestion/factory.py` aporta `build_default_pipeline(base_dir)`. Los lectores no se modificaron: se decidió normalizar en un único punto. `scripts/ingest.py` y `scripts/dump_chunks.py` aceptan `--docs-dir`, `--index-dir` y `--collection` (los valores por defecto son los de desarrollo). `tests/test_ingestion.py` se reescribió (14 pruebas, ejecución por confirmar). Con datos reales: la ingesta del corpus de prueba (9 archivos) dio 180 chunks, 2 de ellos sobre 512 tokens, y 7,3-7,6 s de embeddings en CPU; una segunda ejecución dejó el índice en 180 puntos, lo que confirma que el `document_id` relativo hace idempotente la reindexación.
  - **6.1 Corpus congelado y dataset v1 (borrador).** Corpus en `tests/eval/corpus/local-llm-rag/` (los tres `.md` del proyecto y `retrieval/*.py`) con su propio índice, `data/indexes/eval_qdrant_db/`. Se congela porque los `.md` se reescriben en cada fase y las anclas del dataset dependen de números de línea y del índice de cada chunk. Dataset `tests/eval/dataset_v1.json` (versión `1.0-draft`): 35 preguntas (27 en español y 8 en inglés) y 112 anclas. Categorías: 14 de documentación, 6 de identificador, 4 de código, 4 multi-fuente, 2 ambiguas, 2 de información parcial y 3 sin respuesta documental. `scripts/check_dataset.py` comprueba que las 112 anclas se resuelven a un `chunk_id` actual (resultado: 112 de 112).
  - **6.2 Métricas de recuperación (hecha y verificada).** `src/evaluation/metrics.py`: Recall@K, Precision@K, MRR@K y nDCG@K. `src/evaluation/dataset.py`: carga, validación y resolución de anclas. `tests/test_evaluation_metrics.py` (14 pruebas) y `tests/test_evaluation_dataset.py` (8 pruebas), todas superadas.
  - **6.3 Runner y línea base provisional (hecha).** `src/evaluation/runner.py` y `scripts/run_eval.py` ejecutan las consultas en los tres modos y guardan un JSON en `tests/eval/results/` (id, fecha, versión del dataset, configuración, ranking de los 20 primeros, detalle de los 5 primeros con su grado, posición del primer relevante y puntuación del primer resultado). `tests/test_evaluation_runner.py` (7 pruebas superadas). `scripts/inspect_eval.py` muestra el detalle por consulta; pendiente de ejecutarlo con datos reales.
  - **6.4 Evaluación de la generación (pendiente).** Primero comprobaciones automáticas, sin LLM-juez (un modelo de 1,5B no es fiable como juez): tasa de respuestas con cita válida, referencias inválidas, abstención en las consultas `no` y `partial`, idioma, copia del contexto y caracteres CJK. Se separará el fallo de recuperación (el contexto no contenía el fragmento necesario) del de generación. Faithfulness y Citation Accuracy semántica, con revisión humana sobre una muestra. Requiere GPU. Lo anterior sigue sin código.
    - **Hecho: preguntas estándar de programación (#13).** `scripts/run_programming_eval.py` con `src/evaluation/programming.py`, `programming_questions.toml` (9 de Python, 7 de SQL, 7 sobre varios archivos y 4 sin respuesta) y `sandbox.py`. Los aciertos se comprueban ejecutando el código; «reconoce que no lo sabe» se estima buscando expresiones y conviene revisarlo en las respuestas guardadas. Pendiente: la medición completa, con los manuales.
  - **6.5 Experimentos de una variable cada vez (pendiente).** Peso de BM25 en la fusión (`reciprocal_rank_fusion` ya admite `weights`; falta comprobar si `HybridRetriever` los expone), tamaño y solape de los chunks de código, umbral de relevancia y, si hace falta, un generador de 3B en NF4.
* **Decisiones de implementación:**
  - Los grados 0-3 se asignan sobre anclas `[source, start_line, end_line, chunk_prefix, grade]` y no sobre `chunk_id` fijos: el `chunk_id` es `uuid5(document_id + índice del chunk)` y cambia si se edita el documento o se modifica el chunking. El prefijo del `chunk_id` detecta esa deriva.
  - `answerable` toma tres valores (`yes`, `partial`, `no`) y no es un booleano, para cubrir las tres situaciones de §11.4 de `TECH_STACK.md`.
  - nDCG con ganancia `2^grado - 1`. Precision@K divide siempre por K, para que un buscador que devuelve menos de K resultados (BM25 descarta los de puntuación 0) no salga favorecido. Las consultas sin fragmentos relevantes devuelven `None` y se excluyen de las medias, que informan de cuántas consultas cuentan.
  - El runner exige `limit >= 20` y recibe el retriever ya construido, de modo que se prueba con uno simulado.
  - Alcance de la v1 del producto: una colección general (manuales de lenguajes y buenas prácticas, más el código del proyecto en el que se trabaje, que se lee en directo y no se indexa: `src/project.py`, #7; en Python se siguen sus `import` para añadir las firmas de lo que usa: `src/dependencies.py`, #8; en TypeScript y JavaScript, lo mismo: `src/typescript_dependencies.py`, #9). La orden `cambiar` propone un cambio en un archivo y lo aplica solo si se acepta (`src/change.py`, #10); proponer cambios en varios sitios o archivos a la vez queda fuera. Los documentos por proyecto quedan para la v2; los proyectos solo organizan conversaciones y fijan el modo.
* **Línea base provisional** (`eval_20261129_174700_baseline`, dataset `1.0-draft`, 32 consultas con fragmentos relevantes). Los grados del dataset están sin revisar y la muestra es pequeña, por lo que las diferencias entre modos no son concluyentes:
  - Semántico: Recall@20 0,847, MRR@20 0,855, nDCG@5 0,594, Precision@5 0,400.
  - Léxico: Recall@20 0,814, MRR@20 0,726, nDCG@5 0,520, Precision@5 0,375.
  - Híbrido: Recall@20 0,881, MRR@20 0,875, nDCG@5 0,615, Precision@5 0,419.
  - nDCG@5 por categoría (semántico / léxico / híbrido): identificador 0,449 / 0,491 / 0,569; código 0,542 / 0,644 / 0,597; documentación 0,694 / 0,490 / 0,641; multi-fuente 0,636 / 0,614 / 0,629; parcial 0,844 / 0,761 / 0,830; ambiguas 0,095 / 0,137 / 0,359 (solo 2 consultas).
  - Consultas sin ningún fragmento relevante en el top 5: semántico, `q25` (ninguno en el top 20) y `q29` (puesto 11); léxico, `q01` (puesto 8), `q11` (ninguno) y `q29` (puesto 10); híbrido, `q25` (puesto 9) y `q29` (puesto 17).
  - Puntuación media del primer resultado según `answerable` (`no` / `partial` / `yes`): semántico 0,844 / 0,868 / 0,880; léxico 13,3 / 13,0 / 17,7; híbrido ≈ 0,032 en los tres casos, porque la puntuación RRF depende de la posición. Con solo 3 consultas `no`, no es base suficiente para decidir un umbral de relevancia.
  - "Relevante" incluye cualquier ancla con grado mayor que 0, de modo que `first_relevant_rank` no distingue si el fragmento hallado es el de grado 3 (p. ej. `hybrid.py` en `q01`). Falta comprobarlo con `scripts/inspect_eval.py`.
* **Observaciones sobre el chunking** (vistas en el volcado de `tests/eval/chunks_dump.jsonl`, sin medir de forma sistemática): hay chunks de una sola línea que son solo un título, separados de su cuerpo; el campo `section` casi no se rellena en los `.md`; y en el código conviven el chunk de una clase con los de sus métodos, así que el mismo código puede ocupar varios huecos del top 5.
* **Prueba de humo de generación tras la Fase 6.0** (4 consultas, `scripts/smoke_pipeline.py`, con un índice de desarrollo que contenía versiones desactualizadas de los documentos): las fuentes salen con rutas relativas, y se reproducen las limitaciones de la Fase 5. Ninguna de las 4 respuestas citó fragmentos (`uncited=True`); una copió la etiqueta `[DOCUMENT S1]` en lugar de explicar el motivo; la pregunta sobre Kubernetes, sin información en el corpus, recibió un tutorial genérico sin aviso y con caracteres chinos; y en la consulta sobre `HybridRetriever` los 5 fragmentos fueron `.md`, ninguno de `hybrid.py`. Son 4 ejecuciones deterministas: confirman, pero no cuantifican.
* **Pendiente:**
  - Confirmar la suite completa (`uv run python -m pytest -q`) tras 6.0 y que ningún archivo importe ya `build_pipeline` de `scripts/ingest.py`.
  - Reconstruir el índice de desarrollo con los documentos actuales en una subcarpeta por fuente (el actual contiene versiones antiguas).
  - Medir los defectos de chunking sobre el volcado y decidir con datos si hay que modificar el chunker (cambiaría los `chunk_id` y obligaría a regenerar el volcado y a repetir `check_dataset`).
  - Ejecutar `scripts/inspect_eval.py` con `q01`, `q11`, `q25` y `q29` y decidir si se conserva.
  - Revisar los grados de las 14 preguntas marcadas con `uncertain` y las respuestas esperadas de las preguntas de código; ampliar las consultas sin respuesta (hoy 3) y subir la versión del dataset a `1.0`.
  - Repetir la línea base con el dataset revisado y comprobar que dos ejecuciones dan las mismas métricas.
  - Completar 6.4 y 6.5.
  - Decidir qué manuales se añaden al corpus (lenguaje, formato, idioma y licencia) y medir la escala con miles de chunks (tiempo de embeddings, `refresh()` de BM25, memoria y latencia de consulta).
* **Resultado esperado:** ejecuciones reproducibles y resultados en JSON que permitan comparar configuraciones.

## Fase 7. API backend

* **Objetivo:** exponer el motor RAG mediante una API independiente de los clientes.
* **Ubicación:** `src/api/`.
* **Tecnologías:** FastAPI, REST y Server-Sent Events (SSE).
* **Entrada disponible de la Fase 5:** `RAGGenerator.answer()` y `RAGGenerator.answer_stream()` (emite `("token", str)` y `("done", GenerationResult)`). El modo local de Qdrant admite un único proceso, y `generate_stream` es un generador síncrono: habrá que ejecutarlo fuera del bucle de eventos de FastAPI.
* **Hecho (#14):** preguntas en streaming, fragmentos y dependencias sin modelo y estado (`uv run servir`), con la misma búsqueda y los mismos avisos que la terminal. Formato en el README.
* **Hecho (#15):** gestión de documentos: listar con estado y fragmentos, subir o sustituir y quitar, con ingesta en segundo plano que deja preguntar mientras tanto. Formato en el README.
* **Pendiente:** el cambio de modelo desde la API.
* **Gestión de documentos (v1, colección general):** endpoints para subir o reemplazar, listar (con su número de chunks) y borrar documentos, con ingesta en segundo plano y estado de progreso (embeber en CPU cuesta unos 40 ms por chunk). La API es el único proceso que abre `VectorStore` y tras cada alta o baja rehace la búsqueda por palabras. Reutiliza las piezas de `sync_library` y `VectorStore.list_documents()`.
* **Resultado:** API capaz de gestionar solicitudes y coordinar el acceso al motor RAG.

## Fase 8. Interfaz web

* **Objetivo:** desarrollar la aplicación web para gestionar proyectos y conversaciones e interactuar con el asistente.
* **Ubicación:** `frontend/`.
* **Tecnologías:** React y Vite.
* **Comunicación:** API REST y SSE.
* **Funcionalidades de la v1:** gestión de proyectos y conversaciones (cada proyecto fija el modo `PROGRAMMER` / `CONSULTANT`) y una sección para añadir y quitar documentos de la colección general, que solo ofrece las extensiones con lector registrado. Los documentos por proyecto quedan para la v2.
* **Resultado:** interfaz web conectada al backend.

## Líneas futuras

* Integración con VS Code, como cliente de la API de la Fase 7 (no requiere cambios en el motor RAG). La terminal ya se usa con la orden `preguntar` (`src/cli.py`), que abre el índice directamente.
* Flujos de metodologías ágiles (user stories) y enfoque de programación orientada a modelos: flujos de varios pasos (analizar, descomponer, generar, validar, iterar) con estado, ramas y reintentos.
* Valorar LangGraph, y LangChain si aporta algo, para esos flujos. Los pasos de `src/generation/` son funciones separadas y podrían envolverse como nodos de un grafo sin reescribirse. Aplazado, no descartado.
* Documentos por proyecto (v2): etiqueta de proyecto en el payload y filtro en la recuperación; el asistente podría consultar el código del proyecto activo. En la v1 el código del proyecto de trabajo no se indexa: se lee en cada pregunta (`preguntar --proyecto`).
* Más gramáticas de Tree-sitter: en la biblioteca el chunker por AST solo cubre Python; en el proyecto de trabajo, también TypeScript y JavaScript. El resto del código se trata como texto.
* Si la colección crece (bibliotecas de manuales), valorar Qdrant como servidor local; el límite práctico del modo local no se ha medido.

---

### Resumen de la actualización

**1. Cambios realizados:**

* **Fase 6:** pasa a "En curso" y se detalla por subfases (6.0 a 6.5), con lo hecho y verificado, lo hecho sin verificar y lo pendiente.
* **Fase 5:** la deuda técnica de rutas absolutas y de registro de lectores se marca como resuelta en la Fase 6.0.
* **Fases 1 y 3:** se anotan `factory.py` y `base_dir` (Fase 1), y el segundo índice de evaluación y los parámetros de `VectorStore` (Fase 3).
* **Fases 7 y 8:** se añade la gestión de documentos de la colección general.
* **Líneas futuras:** documentos por proyecto (v2), más gramáticas y Qdrant como servidor.

**2. Decisiones reflejadas:**

* `source` y `document_id` relativos, normalizados en `IngestionPipeline` y no en los lectores.
* Corpus de evaluación congelado en `tests/eval/corpus/` con índice propio; dataset anclado por archivo, líneas y prefijo de `chunk_id`.
* `answerable` con tres valores; métricas con las convenciones de `None`, ganancia exponencial y Precision@K con denominador K.
* v1 con una colección general; documentos por proyecto en la v2.
* Primero comprobaciones automáticas de generación, y un LLM-juez solo si hace falta.

**3. Datos y comprobaciones pendientes (no se han dado por supuestos):**

* Resultado de `uv run python -m pytest -q` tras 6.0 (solo constan como superadas las pruebas de métricas, dataset y runner).
* Reconstruir el índice de desarrollo; el que se usó en la prueba de humo contenía versiones antiguas de los documentos.
* Revisión humana de los grados del dataset y de las respuestas esperadas de código; ampliar las consultas sin respuesta.
* Medición sistemática de los defectos de chunking y comprobación de si `hybrid.py` llega al top 5 en `q01`.
* Evaluación de la generación (6.4), experimentos (6.5) y prueba de escala.
* Registrar el recuento actual de `tests/test_generation.py`, la versión de `rank-bm25` y las versiones exactas de `transformers` y `accelerate` (ver `uv.lock`).
