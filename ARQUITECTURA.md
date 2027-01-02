# ARQUITECTURA.md

# Arquitectura del repositorio

El repositorio separa la documentación, el entorno Python, la aplicación web, el motor RAG, los datos y las pruebas.

## Estructura

```text
local-llm-rag/
├── .venv/                       # Entorno virtual local (no versionar)
├── .python-version              # Versión de Python fijada (3.11)
├── .gitignore
├── pyproject.toml               # Metadatos y dependencias del proyecto
├── uv.lock                      # Resolución reproducible de dependencias
├── README.md
├── TECH_STACK.md
├── ARQUITECTURA.md
├── PLAN_IMPLEMENTACION.md
├── frontend/                    # Aplicación web React + Vite (Fase 8, pendiente)
├── scripts/                     # Utilidades ejecutables con `uv run python -m scripts.<nombre>`
│   ├── download_models.py       # Descarga por adelantado de los modelos que falten en models/
│   ├── model.py                 # Enseña el modelo en uso y los instalados, o cambia de modelo
│   ├── ingest.py                # Pone al día el índice con la carpeta de documentos (--docs-dir, --index-dir, --collection, --prune)
│   ├── dump_chunks.py           # Vuelca los chunks de un índice a jsonl (referencia para anclar el dataset de evaluación)
│   ├── check_dataset.py         # Valida el dataset de evaluación y comprueba sus anclas contra el volcado
│   ├── run_eval.py              # Evaluación de recuperación (semántica, léxica, híbrida) -> JSON en tests/eval/results/
│   ├── run_programming_eval.py  # Mide el modelo con preguntas de programación (ejecuta el código generado)
│   ├── inspect_eval.py          # Detalle por consulta de un resultado de evaluación (pendiente de validar con datos reales)
│   ├── smoke_llm.py             # Prueba de humo del generador y del prompt, con el motor configurado
│   └── smoke_pipeline.py        # Prueba de humo de RAGGenerator con el índice real
├── config.toml                  # Motor, modelo generador y límites por defecto (config.local.toml los cambia en cada ordenador)
├── models/                      # Modelos descargados para uso offline (no versionar)
├── src/
│   ├── model_paths.py           # Configuración ([modelos]): leer, validar y guardar en config.local.toml; local_model_path(): carpeta en models/, descargando si falta
│   ├── model_choice.py          # installed_models(), set_model() e is_same_model(): consultar y cambiar el modelo desde cualquier cliente
│   ├── cli.py                   # Orden `preguntar`: respuesta en streaming con fuentes, o solo los fragmentos (--fragmentos)
│   ├── project.py               # ProjectRetriever: lee el proyecto en directo, sin secretos, y lo combina con los manuales
│   ├── dependencies.py          # DependencyGraph: qué importa cada archivo Python, de qué depende y quién depende de él
│   ├── typescript_splitter.py   # Troceado por AST de TypeScript y JavaScript (código del proyecto)
│   ├── typescript_dependencies.py  # TypeScriptGraph: lo mismo que DependencyGraph, con tsconfig
│   ├── dependencies_cli.py      # gather(): las dependencias de un archivo, sin modelo; la orden `dependencias` las imprime
│   ├── change.py                # Un cambio propuesto: leerlo, aplicarlo sobre el contenido y escribirlo sin riesgo
│   ├── change_cli.py            # Orden `cambiar`: pide el cambio al modelo, enseña las diferencias y confirma
│   ├── index_access.py          # open_index(): abre el índice o explica por qué no se puede (falta, vacío, en uso, dañado o de otro modelo)
│   ├── sync.py                  # sync_library(): indexa solo lo nuevo o cambiado y borra lo que ya no está
│   ├── ingestion/               # Lectura y extracción de documentos (implementado)
│   │   ├── base.py              # ExtractedDocument, DocumentMetadata, BaseReader; relative_source() y document_id_from_source()
│   │   ├── pipeline.py          # IngestionPipeline: extensión -> lector; con base_dir normaliza source y document_id (rutas relativas)
│   │   ├── factory.py           # build_default_pipeline(base_dir): registra los lectores de todos los formatos
│   │   ├── pdf_reader.py        # PDF (PyMuPDF)
│   │   ├── office_reader.py     # .docx / .pptx (python-docx, python-pptx)
│   │   ├── html_reader.py       # HTML (BeautifulSoup)
│   │   ├── markdown_reader.py   # Markdown (markdown-it-py)
│   │   └── code_reader.py       # Código fuente (Tree-sitter)
│   ├── processing/              # Normalización y chunking (implementado)
│   │   ├── base.py              # Chunk, ChunkMetadata, BaseChunker
│   │   ├── text_splitter.py     # Chunker recursivo para documentación y texto
│   │   └── code_splitter.py     # Chunker basado en AST (Python)
│   ├── embeddings/              # Embeddings e indexación vectorial (implementado)
│   │   ├── embedder.py          # Embedder: multilingual-e5-small (CPU), prefijos query/passage
│   │   └── vector_store.py      # VectorStore (Qdrant local, list_documents()) y chunk_to_payload
│   ├── retrieval/               # Búsqueda híbrida (semántica + BM25 + RRF) (implementado)
│   │   ├── base.py              # RetrievalResult
│   │   ├── tokenizer.py         # Tokenizador de BM25 sensible a código (snake_case, camelCase)
│   │   ├── bm25_index.py        # BM25Index (rank-bm25), construido con VectorStore.scroll_all()
│   │   ├── fusion.py            # reciprocal_rank_fusion (función pura)
│   │   └── hybrid.py            # HybridRetriever: search_semantic / search_lexical / search_hybrid
│   ├── generation/              # Prompt, contexto e inferencia del LLM (implementado)
│   │   ├── base.py              # Mode, GenerationConfig, ContextChunk, Exchange, PromptParts, GenerationResult
│   │   ├── token_counter.py     # TokenCounter (Transformers): tokens con el tokenizador del modelo y su plantilla de chat
│   │   ├── language.py          # detect_language(): heurística ES/EN sin dependencias
│   │   ├── prompts.py           # System prompt común + bloques PROGRAMMER / CONSULTANT
│   │   ├── context_builder.py   # RetrievalResult -> fragmentos [S1..Sn]; sanitize() de delimitadores e inyecciones
│   │   ├── history.py           # Selección de intercambios por tokens (más recientes primero)
│   │   ├── prompt_builder.py    # Ensamblado del prompt dentro del presupuesto global (4.096 tokens por defecto)
│   │   ├── llm.py               # LLM (Transformers): modelo en NF4/FP16 en GPU, generate() y generate_stream()
│   │   ├── ollama.py            # OllamaLLM (misma interfaz) y EstimatedTokenCounter (estimación por exceso)
│   │   ├── engine.py            # load_generator(): (llm, counter, config) del motor configurado
│   │   ├── citations.py         # Extracción y validación estructural de referencias [S#]
│   │   └── pipeline.py          # RAGGenerator: consulta -> retrieval -> prompt -> LLM -> respuesta validada
│   ├── asking.py                # Lo que comparten la terminal y la API al atender una pregunta
│   ├── api/                     # API local FastAPI, orden `servir` (preguntas, documentos, dependencias y estado)
│   │   ├── app.py               # Rutas, validación, solo peticiones locales, eventos SSE y desconexión
│   │   ├── service.py           # Índice y generador compartidos, turno de generación y estado
│   │   ├── library.py           # Library: listar, subir y quitar documentos y procesarlos en segundo plano
│   │   └── document_names.py    # Qué nombres y rutas de documento se admiten
│   └── evaluation/              # Evaluación del pipeline RAG (Fase 6 en curso: generación y end-to-end, pendientes)
│       ├── metrics.py           # Recall@K, Precision@K, MRR@K y nDCG@K (funciones puras)
│       ├── dataset.py           # Carga, validación del dataset y resolución de anclas a chunk_id
│       ├── runner.py            # Ejecuta las consultas en los tres modos y calcula métricas por consulta y agregadas
│       ├── programming.py       # Medición con preguntas de programación: comprobaciones, retomar e informe
│       ├── programming_questions.toml  # Las preguntas, con sus pruebas y soluciones de referencia
│       └── sandbox.py           # Ejecuta el código generado en un proceso aparte y acotado
├── data/                        # Estado local (no versionar)
│   ├── documents/               # Biblioteca de documentos fuente: una subcarpeta por fuente (p. ej. local-llm-rag/, manuales/)
│   └── indexes/                 # Índices persistentes: qdrant_db/ (desarrollo) y eval_qdrant_db/ (evaluación)
└── tests/
    ├── test_embedder_sin_nvidia.py  # El Embedder no consulta la gráfica en equipos sin NVIDIA
    ├── test_api.py              # API: eventos, entradas límite, peticiones ajenas, desconexión y simultaneidad
    ├── test_documents.py        # Documentos por la API: nombres, subidas cortadas, estados, borrado y reinicio
    ├── test_cancellation.py     # Dejar de generar con Ollama y con Transformers
    ├── test_model_paths.py      # Configuración, avisos y descarga si falta (Hugging Face simulado)
    ├── test_model_choice.py     # Consulta y cambio de modelo (Ollama simulado)
    ├── test_ollama.py           # Motor Ollama contra un servidor simulado, elección de motor y límites
    ├── test_ingestion.py        # Lectores, pipeline, rutas relativas, document_id estable y fábrica
    ├── test_sync.py             # Actualización de la biblioteca (embedder simulado, Qdrant en carpeta temporal)
    ├── test_processing.py       # Pruebas del módulo de procesamiento
    ├── test_embeddings.py       # Pruebas de embeddings y almacén vectorial (Qdrant)
    ├── test_dependencies.py     # Resolución de import, firmas en el contexto y orden `dependencias`
    ├── test_change.py           # Orden `cambiar`: confirmación, formato, bytes conservados y escritura (generador simulado)
    ├── test_typescript.py       # TypeScript y JavaScript: troceado, import, tsconfig y firmas
    ├── test_project.py          # Lectura en directo del proyecto: exclusiones, git, enlaces y búsqueda
    ├── test_retrieval.py        # Pruebas de recuperación: tokenizador, RRF, BM25 y búsqueda híbrida
    ├── test_generation.py       # Pruebas de la lógica pura de generación (sin GPU): contexto, historial, prompt, citas, saneamiento e idioma
    ├── test_evaluation_metrics.py   # Métricas de recuperación
    ├── test_evaluation_dataset.py   # Validación del dataset y resolución de anclas
    ├── test_evaluation_runner.py    # Runner con un retriever simulado
    ├── test_programming_eval.py     # Preguntas de programación, ejecución acotada, retomar e informe (generador simulado)
    └── eval/                    # Material de evaluación (se versiona; los índices no)
        ├── corpus/              # Corpus congelado (local-llm-rag/: los tres .md y src/retrieval/)
        ├── dataset_v1.json      # Dataset de evaluación (borrador pendiente de revisión)
        ├── chunks_dump.jsonl    # Volcado de los chunks del corpus congelado
        ├── chunks_index.txt     # Índice compacto del volcado
        └── results/             # Resultados de las ejecuciones (JSON)
```

Los módulos marcados como pendientes se incorporarán progresivamente al implementar cada fase (ver `PLAN_IMPLEMENTACION.md`). El reranking no forma parte de la versión inicial; si se incorpora, será una etapa desacoplada dentro de `src/retrieval/`.

## Gestión del entorno Python

- `pyproject.toml` es la fuente de verdad para los metadatos y las dependencias declaradas.
- `uv.lock` registra las versiones resueltas para reproducir el entorno.
- `.python-version` fija la versión de Python utilizada por `uv`.
- `.venv/` contiene el entorno virtual local y debe permanecer fuera del control de versiones.
- `.gitignore` excluye, como mínimo, `.venv/`, `models/`, `data/indexes/qdrant_db/`, `data/indexes/eval_qdrant_db/`, cachés, secretos y artefactos locales que no deban versionarse.
- El índice de PyTorch (`cu130`) se declara con `explicit = true` y solo se usa para `torch`; los demás paquetes proceden de PyPI. Así se evita que la copia antigua de `urllib3` del índice de PyTorch bloquee la resolución de `qdrant-client`.

Comandos habituales:

```powershell
uv sync           # Sincronizar el entorno con pyproject.toml y uv.lock
uv add <paquete>  # Añadir una dependencia al proyecto
uv run <comando>  # Ejecutar un comando dentro del entorno
```

No se utilizará `requirements.txt` como mecanismo principal de gestión de dependencias. Si en el futuro se necesita exportar dependencias para otra herramienta, se tratará como un artefacto derivado y no como fuente de verdad.

## Separación de responsabilidades

- **Frontend (`frontend/`):** interfaz de usuario React + Vite.
- **API (`src/api/`):** comunicación con los clientes mediante FastAPI, REST y SSE.
- **Motor RAG (`src/ingestion/`, `src/processing/`, `src/embeddings/`, `src/retrieval/`, `src/generation/`):** ingesta, procesamiento, embeddings, recuperación y generación. Su lógica debe mantenerse desacoplada de la API y del frontend.
- **Evaluación (`src/evaluation/`):** pipeline de evaluación independiente del pipeline de producción. Su material (corpus congelado, dataset y resultados) vive en `tests/eval/`.
- **Datos (`data/`):** documentos originales e índices locales.
- **Pruebas (`tests/`):** pruebas automatizadas y conjunto de evaluación.

La API no dependerá de una interfaz concreta. El motor RAG podrá ser utilizado por la aplicación web y por futuros clientes compatibles con los contratos de la API.

## Contratos entre módulos

Cada etapa del pipeline produce una representación común, independiente del formato original:

```text
Archivo  ->  [ingestion]  ->  ExtractedDocument  ->  [processing]  ->  Chunk  ->  [embeddings / indexación]
Consulta ->  [retrieval]  ->  RetrievalResult (payload del Chunk)  ->  [generation]  ->  GenerationResult
```

- `ExtractedDocument` y `DocumentMetadata` (`src/ingestion/base.py`): contenido extraído y metadatos de procedencia. Todo lector hereda de `BaseReader`, y `IngestionPipeline` elige el lector según la extensión. `IngestionPipeline` arranca sin lectores: se registran con `register_reader` o se obtiene un pipeline completo con `build_default_pipeline(base_dir)` (`src/ingestion/factory.py`). Con `base_dir`, el pipeline sustituye `source` por la ruta relativa a esa raíz (con `/` como separador) y deriva `document_id` de ella (`document_id_from_source`), de modo que ni `source` ni `document_id` dependen de dónde esté el proyecto; sin `base_dir` se conserva lo que devuelva el lector (ruta absoluta). Conviene una subcarpeta por fuente bajo la raíz para que dos archivos con el mismo nombre no colisionen (deuda técnica de la Fase 5, resuelta en la Fase 6.0).
- `Chunk` y `ChunkMetadata` (`src/processing/base.py`): fragmento con metadatos de contexto (líneas de inicio y fin, sección, elemento contenedor y lenguaje). Todo chunker hereda de `BaseChunker`. El `chunk_id` es un `uuid5` de `document_id` más el índice del chunk dentro del documento (`_chunk_{idx}` en el texto y `_code_chunk_{idx}` en el código): es estable al mover el proyecto o reindexar, pero cambia si se edita el documento o se modifica el chunking. En el código, cada función, método o clase es un chunk (con sus decoradores), y el resto del archivo (`import`, constantes y código suelto) forma chunks `module_root`, numerados después de las definiciones para no cambiar sus identificadores. Un archivo sin definiciones es un único chunk.

- `Embedder` (`src/embeddings/embedder.py`): recibe textos y devuelve vectores normalizados de 384 dimensiones; aplica los prefijos `passage:` (chunks) y `query:` (consultas).
- `VectorStore` (`src/embeddings/vector_store.py`): recibe `Chunk` y sus vectores. `chunk_to_payload` convierte el `Chunk` en el payload de Qdrant (`content`, `chunk_id`, `document_id`, `source`, `content_type`, `language`, `start_line`, `end_line`, `section`, `parent`, `format` y `extra_info`). Devuelve resultados como diccionarios con `id`, `score` y `payload`, que consume la capa de recuperación. Se construye con `collection_name` y `persist_dir`, lo que permite mantener un índice de desarrollo y otro de evaluación (cada carpeta se bloquea por separado).
- `sync_library` (`src/sync.py`): pone el índice al día con la carpeta de documentos y devuelve un `SyncReport` sin escribir en pantalla, para que lo usen los scripts; la API reutiliza sus piezas (`find_documents`, `split_document`, `is_current`) documento a documento. Además del payload del chunk, cada punto guarda `content_hash` (huella del archivo), `index_version` (huella del modelo de embeddings y del código de `src/ingestion/`, `src/processing/` y `embedder.py`) y `document_chunks` (fragmentos del documento). Un documento se vuelve a procesar si alguna no coincide o faltan fragmentos; así se cubren los cambios, los cortes a medias y los índices anteriores, que no tienen marcas. `VectorStore.list_documents()` las lee agrupadas por documento. No se guarda ningún registro aparte del índice.
- `open_index` (`src/index_access.py`): devuelve el `VectorStore` abierto y con contenido, o lanza `IndexUnavailableError` con qué ocurre y qué hacer, sin escribir en pantalla. No crea el índice que falta. La orden `preguntar` (`src/cli.py`) es la que imprime. Que falte o esté vacío es `NoManualsError`: preguntando por un proyecto, se responde sin manuales.
- `ProjectRetriever` (`src/project.py`): tiene el `search_hybrid` de `HybridRetriever`, así que `RAGGenerator` lo usa sin cambios, y no escribe en pantalla. En cada búsqueda lista los archivos (`git ls-files`, o recorriendo la carpeta si no hay git), los trocea y los ordena por palabras compartidas con la pregunta (BM25 en memoria, sin embeddings ni índice), y alterna esos resultados con los de los manuales. Sus payloads llevan `origin="project"`, que llega a `ContextChunk` y a `GenerationResult.sources`. Qué no se lee nunca está en ese módulo. Lo que conviene contar (nada encontrado, repositorios que no se pueden listar) queda en `notices`, y `build_context` mete recortado el archivo pedido (`requested`) si no cabe entero. Llama a git por su ruta, buscada en el `PATH` fuera del proyecto, y sin permitirle descargar ni usar transportes.
- `DependencyGraph` (`src/dependencies.py`): recibe los textos que da `read_files` (la única puerta de lectura del proyecto), así que no abre archivos; analiza con `ast`, sin importar ni ejecutar nada, y no escribe en pantalla. Guarda una tabla de nombres por archivo y prefiere callar a dar un dato falso: lo ambiguo no tiene firma ni se da por inexistente. `ProjectRetriever` añade al final de los resultados la lista de lo que se importa y no se lee y las firmas de lo que usa el código preguntado; `build_context` las mete después del código, sin quitarle nada ni repetirlo, hasta un tercio de su presupuesto tomado de lo que quede libre en el prompt, y cambia una firma por la definición entera si cabe en el presupuesto de fragmentos.
- `change` (`src/change.py`): no escribe en pantalla ni usa el modelo, para que lo puedan usar la API y VS Code. `parse_edit` lee de la respuesta un único par fragmento actual / fragmento nuevo (`SEARCH` / `REPLACE`, el formato está en `EDIT_FORMAT`); `apply_edit` exige que el actual coincida con líneas enteras una sola vez y deja byte a byte lo que no cambia; `check_target` dice si se puede escribir en la ruta y `write_if_unchanged` lo comprueba otra vez y sustituye el archivo de una vez. Quien lo use debe descartar las respuestas cortadas (`llm.truncated`) y pedir confirmación. `cambiar` no usa `RAGGenerator`: manda el archivo entero y, si sobra sitio, las firmas de lo que importa; los manuales no entran.
- `TypeScriptGraph` (`src/typescript_dependencies.py`): la misma interfaz que `DependencyGraph` (comparten `Imports` y el recorrido en los dos sentidos), con tree-sitter. Recibe los textos de `read_files`, incluidos los `.json` (`tsconfig.json`, `package.json`); la raíz solo la usa para saber si existe lo que no ha leído. `ProjectRetriever` usa un grafo por lenguaje, así que un proyecto mixto se analiza entero. El troceado (`src/typescript_splitter.py`) hereda de `CodeSplitter` y está fuera de `src/processing/` a propósito: el código del proyecto no se indexa, y así no cambia `index_version`.
- `RetrievalResult` (`src/retrieval/base.py`): resultado de la recuperación, con `chunk_id`, `score`, `payload` (el del `Chunk` indexado) y la trazabilidad por buscador (`semantic_rank`, `lexical_rank`, `semantic_score`, `lexical_score`). `BM25Index.search` devuelve diccionarios con el mismo formato que `VectorStore.search` (`id`, `score`, `payload`), y `HybridRetriever` ofrece `search_semantic`, `search_lexical` y `search_hybrid`, que devuelven `list[RetrievalResult]`. Un futuro reranker se aplicaría sobre la salida de `search_hybrid`.

- `GenerationConfig` (`src/generation/base.py`): presupuestos de la generación (`max_context_tokens=4096`, `max_rag_tokens=2500`, `max_rag_chunks=5`, `max_history_tokens=500`, `max_new_tokens=512`). `contexto` y `respuesta` de la configuración cambian el primero y el último. Con Transformers se miden con el tokenizador del modelo (exactos); con Ollama, por estimación.
- `ContextChunk` y `Exchange` (`src/generation/base.py`): `ContextChunk` es el fragmento formateado como `[DOCUMENT S#]` con su referencia temporal (`ref`), el `chunk_id` persistente, el texto, los tokens, `source` y las líneas; el mapa `S# -> chunk_id` vive en la lista de `ContextChunk` de cada respuesta. `Exchange` es un par pregunta/respuesta del historial.
- `PromptParts` (`src/generation/base.py`): mensajes en formato chat (`system` / `user` / `assistant`), fragmentos y historial finalmente incluidos, tokens del prompt (exactos con Transformers, estimados por exceso con Ollama) y reserva para la respuesta. `build_prompt` lo construye respetando el presupuesto global: recorta primero el contexto RAG, después el historial, y nunca el system prompt ni la pregunta.
- `GenerationResult` (`src/generation/base.py`): `answer`, `cited_refs` (válidas), `invalid_refs`, `sources` (referencia, `chunk_id`, `source`, líneas y `origin` —`manual` o `project`— de los fragmentos realmente citados), `context_chunks` y `uncited` (había contexto pero la respuesta no cita ningún fragmento válido).
- `RAGGenerator` (`src/generation/pipeline.py`): `answer(question, mode, history, filters)` devuelve un `GenerationResult`; `answer_stream(...)` emite `("token", str)` y al final `("done", GenerationResult)`, pensado para SSE en la Fase 7. Recibe `HybridRetriever` y el generador con su contador y presupuestos (`load_generator()`) ya construidos, sin conocer FastAPI ni el frontend.
- `Cancellation` (`src/generation/base.py`): los dos generadores admiten `generate_stream(..., cancel=...)`. Al cancelar, `OllamaLLM` corta la conexión (aunque aún no haya llegado nada) y Ollama deja de generar; `LLM` para en el siguiente token mediante un criterio de parada, que también actúa si se cierra el generador.
- API (`src/api/`): escucha en `127.0.0.1`; antes de atender comprueba `Host`, `Origin`, `Sec-Fetch-Site` y que un `POST` sea JSON y que todo cuerpo declare un tamaño acotado (2 MB; 50 MB un documento, que además se cuenta al recibirlo). El índice se abre cuando hace falta, se usa siempre desde un hilo y se cierra con el servidor. Las respuestas se generan de una en una, cada una en su hilo, fuera del bucle de eventos; si quien pregunta se desconecta, se cancela. El generador se vuelve a cargar solo si cambia `[modelos]`. Las dependencias salen de `gather()` (`src/dependencies_cli.py`), lo mismo que imprime la orden. El formato de peticiones y eventos está en el README.
- `Library` (`src/api/library.py`): no guarda estado en disco; el de cada documento sale de comparar el archivo con el índice. Procesa en su propio hilo y pide al del índice cada paso (vectorizar de 8 en 8 fragmentos; guardarlos y borrarlos de 64 en 64), de modo que una pregunta, la lista, un `DELETE` o el cierre esperan como mucho una tanda (unas décimas de segundo) y, si ha cambiado algo, que se rehaga la búsqueda por palabras de toda la biblioteca, que crece con ella (unos 3 s con 5.000 fragmentos y 13 s con 20.000); los archivos, el índice y la lista de pendientes se tocan solo en ese hilo. La relación de documentos indexados, con los puntos de cada uno, se lee una vez al abrir el índice (`Assistant.indexed_documents`) y la mantienen `start_change`, `delete_points` y `add_chunks`, lo único que escribe; si una escritura falla, se vuelve a leer. Un documento al que le faltan fragmentos (`is_partial`: se está guardando o borrando, o se cortó) no se busca ni se cuenta (`VectorStore.hidden`), así que nunca se mezclan versiones: se borra la anterior, se guarda la nueva y aparece entera. Lo que quedó a medias se vuelve a procesar o, si ya no tiene archivo, se termina de borrar. `preguntar` y `scripts.ingest` no ocultan nada. El documento se lee de una copia, en un hilo que se corta (con una excepción lanzada desde fuera) si se quita, se sustituye o se cierra el servidor; la búsqueda por palabras se rehace en la siguiente pregunta, al empezar a cambiar un documento indexado y al terminar de guardarlo. La subida se recibe en un archivo que la ingesta no lee y se renombra al terminar.
- La validación de referencias es solo estructural (el identificador citado existe entre los fragmentos proporcionados); la correspondencia semántica entre afirmación y fuente se evalúa en la Fase 6.

- Dataset de evaluación (`tests/eval/dataset_v1.json`, `src/evaluation/dataset.py`): cada pregunta tiene `id`, `query`, `lang`, `category`, `answerable` (`yes` / `partial` / `no`), `expected_answer` y `relevant`, una lista de anclas `[source, start_line, end_line, chunk_prefix, grade]` con grados 0-3. Las anclas se resuelven a `chunk_id` contra `chunks_dump.jsonl`; si el prefijo no coincide (cambio de corpus o de chunking) se detecta como deriva. Un chunk que acaba en la misma línea, empieza antes (porque ahora incluye su decorador) y conserva el prefijo sigue resolviendo el ancla. `resolve_relevance` devuelve `{query_id: {chunk_id: grado}}`, el formato que consume `metrics.py`.
- Métricas (`src/evaluation/metrics.py`): reciben la lista ordenada de `chunk_id` y el diccionario de grados. Devuelven `None` cuando la consulta no tiene fragmentos relevantes, y `aggregate` ignora esos casos e informa de cuántas consultas cuentan (`n`).
- Preguntas de programación (`src/evaluation/programming.py`, `programming_questions.toml`): responden con `RAGGenerator.answer()` en modo `PROGRAMMER`, sin documentos y con el índice que se indique, y comprueban cada respuesta ejecutándola con `sandbox.py`. `llm.truncated` (en los dos motores) dice si la respuesta llegó al límite de tokens. El sandbox acota tiempo, memoria, salida, procesos hijos y variables de entorno, pero no el acceso a archivos ni a la red.
- Runner (`src/evaluation/runner.py`): recibe cualquier objeto con `search_semantic`, `search_lexical` y `search_hybrid` y devuelve un resultado serializable a JSON: métricas por consulta, resumen global, por categoría y por idioma. No conoce Qdrant ni los modelos.

Los módulos posteriores (recuperación, generación) consumen únicamente `Chunk` o los payloads derivados de él, sin conocer el formato de origen. La generación recibe los `RetrievalResult` y trabaja con su `payload`.
