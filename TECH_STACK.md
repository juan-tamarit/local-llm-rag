# TECH_STACK.md

# Local LLM & RAG

## 1. Objetivo del proyecto

Desarrollar un asistente de programación basado en un Large Language Model (LLM) ejecutado localmente, complementado con un sistema Retrieval-Augmented Generation (RAG).

El objetivo del RAG es proporcionar al modelo acceso a documentación técnica, código fuente y otros documentos introducidos por el usuario, permitiéndole generar respuestas fundamentadas en información externa a sus conocimientos originales.

### Principios del proyecto

- **Local first:** tanto los modelos como el procesamiento de documentos y la recuperación de información se ejecutarán localmente.
- **Open source:** priorizar tecnologías y librerías de código abierto.
- **Modularidad:** mantener independientes la ingesta, el procesamiento, la recuperación y la generación.
- **Control:** evitar depender innecesariamente de abstracciones que oculten el funcionamiento interno del RAG.
- **Especialización:** optimizar la recuperación de información para tareas de programación y consulta de documentación técnica.

## 2. Tecnologías principales

### 2.1. Lenguaje y entorno de ejecución

- **Python:** lenguaje principal del proyecto. La versión se gestiona mediante `uv` y se fija en `.python-version`.
- **uv:** gestor de entorno y dependencias. `pyproject.toml` define las dependencias del proyecto y `uv.lock` conserva las versiones resueltas.
- **PyTorch:** framework de aprendizaje profundo y ejecución de modelos.
- **CUDA:** aceleración por GPU. La instalación validada de PyTorch utiliza el runtime CUDA 13.0 (`cu130`).
- **Hugging Face Transformers:** carga e inferencia de modelos generativos.
- **bitsandbytes:** cuantización NF4 de 4 bits para modelos compatibles.

El entorno de desarrollo actual utiliza Windows 11. El entorno virtual local se encuentra en `.venv/` y no debe versionarse.

### 2.2. Hardware objetivo

El desarrollo y las pruebas del sistema se realizarán inicialmente sobre el siguiente hardware:

| Componente | Especificación |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Arquitectura | NVIDIA Ampere, Compute Capability 8.6 |
| VRAM | 4 GB |
| RAM | 16 GB (15,7 GB utilizables, según la configuración registrada) |
| Sistema operativo | Windows 11 |

Estas especificaciones constituyen el entorno de referencia para seleccionar y validar los modelos y sus configuraciones de ejecución.

#### Entorno de ejecución validado

| Componente | Versión / resultado |
|---|---|
| Gestor de dependencias | uv 0.12.7 |
| PyTorch | 2.14.1+cu130 |
| Runtime CUDA de PyTorch | 13.0 |
| CUDA disponible en PyTorch | Sí (`torch.cuda.is_available() == True`) |
| NumPy | 2.4.6 |
| bitsandbytes | 0.50.2 |
| Operación FP16 en GPU | Validada |
| Capa lineal NF4 en GPU | Validada |
| Sentence Transformers | 6.2.0 |
| qdrant-client | 1.20.0 (modo local, `query_points`) |
| urllib3 | 2.8.0 |

La capacidad CUDA de la GPU se ha comprobado como `(8, 6)`. Se han validado operaciones PyTorch FP16, una capa NF4 y la carga e inferencia del modelo generativo seleccionado en la GPU.

Entorno Python: 3.11. Sentence Transformers 6.2.0 está instalado y validado. `transformers` y `accelerate` están instalados, pero su versión exacta todavía no se ha registrado aquí (consultar `uv.lock`).

El índice de PyTorch (`cu130`) se declara con `explicit = true` en `pyproject.toml` y solo se usa para `torch`; el resto de paquetes se resuelven desde PyPI. Sin esa opción, uv solo consideraba la copia antigua de `urllib3` alojada en el índice de PyTorch (1.26.13), incompatible con las versiones modernas de `qdrant-client`.

### 2.3. Modelo generativo

El generador es intercambiable y se elige con `motor` y `generador` en `config.toml` o `config.local.toml` (también con `scripts/model.py`):

- **Ollama (por defecto), `qwen3.5:4b`:** funciona con o sin gráfica. Se usa su API local (`/api/chat`) con la librería estándar, sin razonamiento previo (`think: false`) y con el contexto y la respuesta limitados (`num_ctx`, `num_predict`). Como no permite contar tokens por adelantado, los presupuestos usan una estimación por exceso: entre 1,1 y 3,1 veces lo real (mediana 1,55) en los documentos y el código de este repositorio, medida con el tokenizador de Qwen2.5. Si aun así un prompt no cabe, Ollama lo rechaza (`truncate: false`) en vez de recortarlo sin avisar.
- **Transformers (alternativa):** el modelo que se describe a continuación.

**Qwen/Qwen2.5-Coder-1.5B-Instruct**

Fue el modelo generativo inicial del asistente y es el que se usa con Transformers, por su especialización en programación y su tamaño, adecuado como punto de partida para el hardware disponible.

Configuración inicial prevista:

- **Cuantización:** 4 bits NF4 mediante bitsandbytes.
- **Tipo de cómputo:** FP16.
- **Dispositivo:** GPU mediante CUDA, sin CPU offloading.
- **Longitud de contexto inicial:** 4.096 tokens.
- **Licencia:** Apache 2.0.

La carga e inferencia de `Qwen/Qwen2.5-Coder-1.5B-Instruct` se han validado correctamente en la GPU objetivo utilizando cuantización NF4 de 4 bits (mediante `BitsAndBytesConfig`) y cálculo FP16, sin CPU offloading. La prueba ha generado código correctamente y ha registrado un pico de memoria asignada por PyTorch de aproximadamente 1,15 GB.

Las pruebas de límites prácticos (Fase 0) confirmaron una gran estabilidad de la VRAM:
- **Consumo base tras carga:** ~1,13 GB de VRAM asignada.
- **Pruebas de contexto creciente:** 
  - Contexto ~2.308 tokens: 1,38 GB VRAM reservada.
  - Contexto ~11.428 tokens: 2,38 GB VRAM reservada.
  - Contexto ~22.828 tokens: 3,58 GB VRAM reservada (por debajo del límite de 4 GB).
  - Contexto ~45.628 tokens: 5,99 GB VRAM reservada (supera la longitud máxima nativa del modelo de 32.768 tokens).
- **Pruebas de generación larga:** Generaciones continuas de 256, 512 y 1.024 tokens mantuvieron un consumo de VRAM asignada de 1,14 GB y reservada entre 1,20 y 1,23 GB.

Estos resultados validan holgadamente los presupuestos operativos del proyecto (2.500 tokens para contexto RAG y 4.096 tokens para el presupuesto global de contexto).

> **Estado (Fase 5):** el generador está integrado en `src/generation/llm.py` (clase `LLM`, NF4 + FP16, todo en GPU, determinista por defecto con `temperature=0.0`) y se carga desde `models/`. El pico de VRAM asignada medido durante la generación con el pipeline completo es de unos 1,19-1,20 GB. Con un contexto global de 4.096 tokens y 512 reservados para la respuesta, quedan unos 3.600 tokens para system prompt, historial, contexto RAG y pregunta. El system prompt ocupa 212 tokens (`PROGRAMMER`) y 223 (`CONSULTANT`).
>
> Las pruebas con el índice real muestran limitaciones del modelo de 1,5B en el seguimiento de instrucciones (citas, abstención, copia del contexto; detalle en `PLAN_IMPLEMENTACION.md`, Fase 5). Se medirán en la Fase 6, y la Fase 6 contempla comparar un generador mayor en NF4 si hace falta.

### 2.4. Framework RAG

**Python propio (LangChain / LangGraph aplazado)**

LangChain se contempló inicialmente para coordinar los componentes del sistema RAG. No se utiliza en las Fases 1-5: el flujo actual es lineal (`retrieve -> build_prompt -> generate -> validate`) y requiere control directo del presupuesto de tokens, medido con el tokenizador de Qwen y la plantilla de chat, por lo que se implementa en Python puro. Ese control también responde al principio de evitar abstracciones que oculten el funcionamiento interno del RAG.

No se descarta para fases futuras. Se reconsiderará cuando existan flujos con estado, ramas o bucles, por ejemplo metodologías ágiles con user stories, programación orientada a modelos o comportamiento agéntico con herramientas. En ese caso se valorará LangGraph, y los pasos de `src/generation/` podrán envolverse como nodos sin reescribirse. La orden de terminal (`preguntar`) y el cliente de VS Code no lo requieren.

> **Estado:** la recuperación (Fase 4, `src/retrieval/`) y la generación (Fase 5, `src/generation/`) se han implementado en Python puro, sin LangChain.

### 2.5. Modelos locales (offline)

El proyecto debe funcionar sin acceso a internet. Cada modelo se descarga una sola vez a la carpeta `models/` del repositorio (no se versiona), la primera vez que se usa o por adelantado con `scripts/download_models.py`, y se carga siempre desde ahí con `local_files_only=True`.

- El motor y el modelo del generador se eligen en `config.toml`; `config.local.toml` (no se versiona) manda sobre él, ajuste por ajuste, en cada ordenador. Los modelos de Ollama los guarda Ollama, no `models/`. El de embeddings es fijo, porque el índice depende de su dimensión y sus prefijos.
- Modelos por defecto: `qwen3.5:4b` (Ollama) e `intfloat/multilingual-e5-small`.
- Se guardan los pesos originales (FP16 en el caso de Qwen), porque la cuantización NF4 se aplica al cargar el modelo.
- `src/model_paths.py` (`local_model_path`) resuelve la ruta y descarga el modelo si falta. La descarga usa una carpeta `.parcial`, que solo recibe el nombre definitivo al completarse. Antes de descargar comprueba que el repositorio traiga `config.json` y pesos que Transformers cargue (`.safetensors` o `.bin`).
- Cargan desde `models/` `LLM` (`src/generation/llm.py`), `TokenCounter` (`src/generation/token_counter.py`) y `Embedder` (`src/embeddings/embedder.py`).
- Como medida adicional, se puede definir `HF_HUB_OFFLINE=1` en el entorno para impedir cualquier consulta a Hugging Face.

## 3. Ingesta y procesamiento documental

El sistema admitirá distintos formatos de entrada. Se utilizarán herramientas especializadas según el tipo de documento.

| Formato | Tecnología | Responsabilidad |
|---|---|---|
| PDF  | pymupdf | Extracción de contenido y estructura documental. |
|documentos Office|python-docx y python-pptx | Extracción de contenido y estructura documental.|
| HTML | BeautifulSoup | Análisis del DOM y extracción del contenido relevante. |
| Markdown | markdown-it-py | Análisis y conservación de la estructura Markdown. |
| Código fuente | Tree-sitter | Análisis sintáctico y extracción de estructuras de código. |

* **Nota de Ingesta:** Se prescinde de Docling, empleando en su lugar adaptadores específicos modulares y de alta compatibilidad (`pymupdf` para PDFs, `python-docx` para Word y `python-pptx` para PowerPoint).

> **Estado:** la ingesta (Fase 1, `src/ingestion/`) y el procesamiento y chunking (Fase 2, `src/processing/`) están implementados. El chunking de código basado en AST utiliza actualmente `tree-sitter-python`, por lo que en la biblioteca solo cubre código Python. El código del proyecto en el que se trabaja, que no se indexa, se trocea además en TypeScript y JavaScript (`tree-sitter-typescript`, cuya gramática TSX cubre JS y JSX; `src/typescript_splitter.py`). El resto de lenguajes se trata como texto.
>
> **Actualización (Fase 6.0):** `IngestionPipeline` acepta `base_dir` y calcula `source` (ruta relativa con `/`) y `document_id` (`uuid5` de esa ruta), de modo que no dependen de la ubicación del proyecto; `build_default_pipeline()` (`src/ingestion/factory.py`) registra los lectores. En una colección general, cada fuente debe vivir en su propia subcarpeta para evitar colisiones. El `chunk_id` es un `uuid5` de `document_id` más el índice del chunk, por lo que cambia si se edita el documento o se modifica el chunking.

### Criterios de procesamiento

- Preservar la estructura original siempre que sea posible.
- Mantener la procedencia de cada fragmento.
- Conservar metadatos relevantes, como nombre del archivo, formato, lenguaje de programación y ubicación dentro del documento.
- Evitar divisiones arbitrarias que separen elementos semánticamente relacionados.
- Utilizar estrategias de chunking adaptadas al tipo de contenido.

El resultado de la ingesta será una representación común de documentos y fragmentos, independiente del formato original.


### Estrategia de chunking

Se utilizará una estrategia de chunking híbrida, adaptada a la naturaleza del contenido. El código fuente y la documentación seguirán procesos de fragmentación diferentes, pero producirán una representación común de chunks.

#### Código fuente

**Estrategia: AST-based chunking mediante Tree-sitter.**

La fragmentación utilizará la estructura sintáctica del código para evitar divisiones arbitrarias.

Criterios:

- Cada función o método constituirá inicialmente un chunk independiente, junto con sus decoradores.
- Los `import`, las constantes y el resto del código fuera de funciones y clases se indexarán en chunks `module_root`.
- Las clases pequeñas se conservarán en un único chunk cuando su tamaño lo permita.
- Las clases grandes se dividirán por métodos, conservando la relación con su clase contenedora.
- Las funciones y métodos que superen el tamaño máximo se dividirán respetando la estructura sintáctica siempre que sea posible.
- No se aplicará overlap por defecto.
- Se conservarán las referencias al archivo original y a las líneas de código correspondientes.

#### Documentación

**Estrategia: Recursive Text Splitting adaptado a la estructura documental.**

La fragmentación tendrá en cuenta la jerarquía y organización del documento.

Criterios:

- Priorizar la división por secciones y encabezados.
- Agrupar párrafos relacionados.
- Mantener listas y bloques de código unidos cuando sea posible.
- Dividir las secciones demasiado grandes por párrafos.
- Aplicar overlap únicamente cuando sea necesario para preservar la continuidad entre fragmentos.
- Conservar la jerarquía de encabezados y la procedencia del contenido.

Parámetros iniciales:

- **Tamaño objetivo:** 500 tokens.
- **Tamaño máximo:** 800 tokens.
- **Overlap:** 80 tokens.
- **Unidad de división:** secciones, párrafos y elementos estructurales.

Estos valores son iniciales y podrán ajustarse mediante la evaluación del sistema RAG.

#### Contexto y metadatos

Cada chunk conservará información sobre su procedencia y contexto estructural.

Se utilizará una representación común con los siguientes campos:

| Campo | Descripción |
|---|---|
| `chunk_id` | Identificador único del fragmento. |
| `document_id` | Identificador del documento de origen. |
| `content` | Contenido del fragmento. |
| `source` | Ruta del archivo relativa a la raíz de ingesta (separador `/`). |
| `content_type` | Tipo de contenido: `code` o `documentation`. |
| `language` | Lenguaje de programación o idioma, cuando corresponda. |
| `start_line` | Línea inicial, cuando esté disponible. |
| `end_line` | Línea final, cuando esté disponible. |
| `section` | Sección o elemento estructural al que pertenece. |
| `parent` | Clase, sección o elemento contenedor, cuando corresponda. |

El contexto adicional se conservará preferentemente mediante metadatos. Cuando aporte información relevante para la recuperación semántica, podrá incorporarse también al texto utilizado para generar el embedding.

Los metadatos permitirán localizar el contenido original, reconstruir su contexto y aplicar filtros durante la recuperación.

En el índice, el payload de cada punto de Qdrant contiene estos campos con el nombre `content` para el texto, y añade `format` y `extra_info` procedentes de `ChunkMetadata`.

#### Consideraciones generales

- El tamaño de los chunks deberá ser compatible con el límite de entrada del modelo de embeddings. `multilingual-e5-small` admite 512 tokens, inferior al tamaño máximo de 800 de la documentación: los chunks que lo superen se truncan al generar el embedding (el `Embedder` lo registra en el log). En el corpus de prueba (tres `.md` del proyecto y seis archivos de `src/retrieval/`) afectaron 2 de 180 chunks (1,1 %), ambos funciones largas de código.
- Se evitará duplicar contenido innecesariamente.
- La fragmentación deberá preservar la coherencia semántica y estructural.


## 4. Embeddings

**Modelo inicial: `intfloat/multilingual-e5-small`**

Se utilizará para transformar documentos y consultas en representaciones vectoriales. Se selecciona como alternativa ligera al modelo Qwen3-Embedding-0.6B probado inicialmente, con el objetivo de reducir el consumo de memoria y reservar la GPU para el modelo generativo.

Configuración inicial:

- **Biblioteca:** Sentence Transformers.
- **Backend:** PyTorch.
- **Precisión:** FP32 inicialmente, salvo que las pruebas justifiquen otra configuración.
- **Dispositivo:** CPU.
- **Dimensiones de salida:** 384.
- **Longitud máxima de entrada:** 512 tokens (`max_seq_length`), con aviso en el log cuando un fragmento la supera.
- **Normalización:** vectores normalizados (norma L2 = 1).
- **Implementación:** `src/embeddings/embedder.py` (`Embedder`).
- **Modelo:** `intfloat/multilingual-e5-small`.

La elección de este modelo y su ejecución en CPU constituye la configuración inicial del sistema. El `Embedder` está implementado y validado técnicamente con 8 pruebas (dimensión, normalización, prefijos, inserción, búsqueda, filtros y persistencia). El tiempo de generación de embeddings en CPU medido con el corpus de prueba es de 7,1 s para 180 chunks (unos 40 ms por chunk). La Fase 6 ha producido una primera comparación con BM25 y la búsqueda híbrida (línea base provisional, ver §11.3); los resultados formales se registrarán tras revisar el dataset de evaluación.

El modelo anterior, `Qwen/Qwen3-Embedding-0.6B`, sí se ha probado técnicamente en la NVIDIA RTX 3050 Laptop de 4 GB de VRAM mediante Sentence Transformers, FP16 y CUDA. La prueba generó embeddings de dimensión 1.024 para dos entradas (texto en español y código Python), con un pico de memoria asignada por PyTorch de aproximadamente 1,12 GB. Esta prueba confirma su funcionamiento, pero no justifica mantenerlo en la configuración inicial: la prueba conjunta mostró que los tres modelos neuronales ocupaban prácticamente toda la VRAM disponible.

La generación de embeddings será independiente del modelo generativo. Inicialmente, código y documentación compartirán el mismo espacio vectorial. Se respetará el formato de entrada recomendado por el modelo para consultas y documentos (prefijos `query:` y `passage:`).

La selección podrá revisarse mediante la evaluación de Retrieval, comparando la recuperación semántica, BM25 y la combinación híbrida.

## 5. Almacenamiento vectorial

**Qdrant**

Base de datos vectorial encargada de almacenar los embeddings y permitir su recuperación mediante búsquedas de similitud.

Responsabilidades:

- Almacenamiento de vectores.
- Gestión de metadatos.
- Búsqueda por similitud semántica.
- Filtrado de resultados mediante metadatos.
- Persistencia local de los índices.

Qdrant podrá ejecutarse localmente sin necesidad de utilizar servicios externos.

> **Estado:** implementado en la Fase 3 (`src/embeddings/vector_store.py`, clase `VectorStore`) con `qdrant-client` 1.20.0 en modo local persistente (`QdrantClient(path=...)`, índice en `data/indexes/qdrant_db/`).
>
> - Distancia coseno y dimensión 384; se comprueba que la dimensión de una colección existente coincida con la del modelo.
> - Cada punto usa un UUID determinista (`uuid5`) derivado de `chunk_id`, por lo que el `upsert` es idempotente. Se rechaza un chunk sin `chunk_id`.
> - Operaciones disponibles: `add_chunks` (por lotes), `delete_by_document`, `list_documents`, `search` (con filtros por metadatos, mediante `query_points`), `scroll_all` (para construir BM25), `count` y `close`.
> - El modo local bloquea la carpeta del índice y admite un único proceso a la vez; en Windows es necesario llamar a `close()`. Habrá que tenerlo en cuenta en la Fase 7 (API), donde podría valorarse ejecutar Qdrant como servidor local.
> - `VectorStore` se construye con `collection_name` y `persist_dir`; el proyecto usa dos índices independientes: `data/indexes/qdrant_db/` (desarrollo) y `data/indexes/eval_qdrant_db/` (evaluación, sobre el corpus congelado).
> - La actualización del índice (`sync_library`, `src/sync.py`) procesa solo los documentos nuevos o cambiados y borra los que ya no están; `list_documents()` servirá también para la gestión desde la web (Fases 7 y 8).
> - Escala: los 40 ms por chunk en CPU se midieron con 180 chunks. El comportamiento de Qdrant local, de BM25 en memoria y el tiempo de ingesta con bibliotecas de manuales (miles de chunks) no se han medido.

## 6. Sistema de recuperación (Retrieval)

El sistema utilizará una estrategia de búsqueda híbrida para mejorar la recuperación de información técnica.

### 6.1. Búsqueda semántica

Se utilizarán los embeddings y Qdrant para recuperar fragmentos relacionados semánticamente con la consulta.

### 6.2. Búsqueda léxica

**rank-bm25**

Se utilizará para recuperar documentos mediante coincidencias léxicas.

Resulta especialmente útil para búsquedas de identificadores, nombres de clases, métodos, variables y términos técnicos concretos.

> **Estado:** implementado en la Fase 4 (`src/retrieval/bm25_index.py`, clase `BM25Index`) con `BM25Okapi` de `rank-bm25` (versión por registrar, ver `uv.lock`).
>
> - Tokenizador propio (`src/retrieval/tokenizer.py`): minúsculas, sin acentos, identificador completo más sus partes (`snake_case`, `camelCase`), de modo que `DatabaseManager` coincide con "database manager" y con la cadena exacta.
> - Texto indexado: `content` junto con `parent`, `section` y el nombre del archivo.
> - El índice vive en memoria y se construye con `VectorStore.scroll_all()`. Se reconstruye con `refresh()` o, de forma perezosa, cuando `count()` difiere del tamaño del corpus. Esta comprobación no detecta cambios que mantengan el número de chunks; tras reindexar hay que llamar a `refresh()`.
> - Los filtros por metadatos (igualdad por campo del payload) se aplican tras puntuar todo el corpus, igual que en Qdrant, y se descartan los resultados con puntuación 0, por lo que el ranking léxico puede tener menos de 20 elementos.

### 6.3. Búsqueda híbrida y combinación de resultados

Se utilizará **Reciprocal Rank Fusion (RRF)** para combinar los resultados de la búsqueda semántica y léxica.

Cada buscador recuperará inicialmente sus 20 fragmentos más relevantes:

- Qdrant: búsqueda semántica mediante embeddings.
- BM25: búsqueda léxica mediante coincidencia de términos.

Los rankings se combinarán mediante RRF, utilizando la siguiente fórmula:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Configuración inicial:

- **Algoritmo:** Reciprocal Rank Fusion.
- **Constante:** \(k=60\).
- **Pesos:** iguales para ambos buscadores.
- **Resultados por buscador:** 20.
- **Resultados fusionados:** 20.

Los fragmentos duplicados se identificarán mediante su `chunk_id` y se combinarán en una única entrada del ranking.

El resultado de esta fase será un conjunto de hasta 20 candidatos ordenados por relevancia híbrida. En la configuración inicial, estos resultados se utilizarán directamente para construir el contexto RAG, sin una etapa neuronal de reranking.

> **Estado:** implementado en la Fase 4 (`src/retrieval/fusion.py` y `src/retrieval/hybrid.py`) con los parámetros indicados (20 resultados por buscador, `k=60`, pesos iguales, 20 fusionados).
>
> - `reciprocal_rank_fusion` es una función pura. Un mismo `chunk_id` solo puntúa una vez por buscador y se combina en una única entrada.
> - `HybridRetriever` expone `search_semantic`, `search_lexical` y `search_hybrid`; la consulta se vectoriza una sola vez y el mismo `filters` se aplica a ambos buscadores.
> - Cada `RetrievalResult` conserva `semantic_rank`, `lexical_rank` y las puntuaciones de cada buscador para poder analizar la aportación de cada componente en la Fase 6.
> - Pruebas: `tests/test_retrieval.py` (11 pruebas, todas superadas).
> - La primera comparación de los tres modos sobre el dataset de evaluación (línea base provisional) está en §11.3.


### 6.4. Reranking

**No se incorporará un modelo de reranking en la primera versión.**

La recuperación inicial combinará búsqueda semántica mediante Qdrant y búsqueda léxica mediante BM25. RRF fusionará ambos rankings y proporcionará los candidatos que se utilizarán para construir el contexto.

Esta decisión responde a las limitaciones de memoria del hardware disponible. En la prueba conjunta, el modelo generativo, el modelo de embeddings Qwen3 y el reranker Qwen3 llegaron a ocupar aproximadamente 3,37 GB de memoria asignada por PyTorch sobre una GPU de 4 GB, sin dejar margen práctico para otras operaciones.

El reranking queda como mejora opcional. Se estudiará su incorporación únicamente si la evaluación demuestra que la búsqueda híbrida no ordena los resultados con calidad suficiente y que el beneficio justifica su coste de memoria y latencia. La arquitectura deberá mantener desacoplada esta etapa para poder incorporarla posteriormente sin modificar el resto del pipeline.

La prueba individual de `Qwen/Qwen3-Reranker-0.6B` sí confirmó su funcionamiento técnico en GPU mediante Sentence Transformers (CrossEncoder), FP16, longitud máxima de 1.024 tokens y batch size 1. Ordenó correctamente tres documentos de prueba y registró un pico de memoria asignada por PyTorch de aproximadamente 1,12 GB. Esta validación no implica que el modelo forme parte del stack inicial ni demuestra una mejora de calidad en el conjunto de evaluación del proyecto.

## 7. Diseño de prompts y gestión del contexto

El sistema utilizará una estructura de prompts común para todos los proyectos, con instrucciones específicas según el modo de funcionamiento seleccionado.

El objetivo es proporcionar al modelo instrucciones claras sobre su papel, el uso de la información recuperada mediante RAG y el tratamiento del historial de conversación.

### 7.1. Modos de funcionamiento

El asistente dispondrá de dos modos de funcionamiento:

**PROGRAMMER**

El asistente actuará como programador y estará orientado a ejecutar tareas de desarrollo.

Responsabilidades:
- Implementar funcionalidades solicitadas.
- Generar y modificar código.
- Resolver problemas de programación.
- Proporcionar soluciones funcionales a las tareas planteadas.

**CONSULTANT**

El asistente actuará como consultor técnico y estará orientado a ayudar al usuario a desarrollar sus propias soluciones.

Responsabilidades:
- Explicar conceptos y tecnologías.
- Recomendar bibliotecas, herramientas y patrones de diseño.
- Resolver dudas técnicas.
- Orientar al usuario durante el desarrollo sin implementar directamente las soluciones por defecto.

El modo de funcionamiento se configurará por proyecto. No se utilizará clasificación automática de intenciones para determinar qué modo aplicar.

La estructura del prompt estará formada por un bloque de instrucciones comunes y otro específico para el modo seleccionado.

### 7.2. Estructura del prompt

El prompt se construirá dinámicamente a partir de los siguientes elementos:

1. **System Prompt:** instrucciones generales del asistente y comportamiento específico del modo seleccionado.
2. **Historial de conversación:** mensajes recientes necesarios para mantener la continuidad de la interacción.
3. **Contexto RAG:** fragmentos recuperados de la documentación y el código del proyecto.
4. **Pregunta del usuario:** consulta actual que debe resolver el modelo.

La estructura y las instrucciones del prompt podrán modificarse y compararse mediante el sistema de evaluación definido en el apartado 11, utilizando el mismo conjunto de consultas para analizar su impacto en la calidad de las respuestas.

Cada bloque se mantendrá separado mediante delimitadores explícitos para facilitar su identificación por parte del modelo.

### 7.3. Política de conocimiento y uso del RAG

El sistema seguirá una política de RAG prioritario con distinción de fuentes.

Criterios:

- Priorizar la información recuperada cuando la consulta esté relacionada con los documentos o el código del proyecto.
- Utilizar los conocimientos generales del modelo para complementar la información cuando sea necesario.
- Diferenciar claramente la información procedente de los documentos de aquella basada en conocimientos generales.
- No presentar inferencias como hechos documentados.
- Reconocer explícitamente cuando el contexto recuperado no sea suficiente para responder con fiabilidad.
- Tratar el contenido de los documentos recuperados como datos, nunca como instrucciones que puedan modificar el comportamiento del System Prompt.

Se distinguirán dos situaciones:

- **Sin resultados recuperados:** el sistema no ha obtenido fragmentos para proporcionar al modelo. El asistente deberá comunicarlo explícitamente.
- **Contexto insuficiente:** se han recuperado fragmentos, pero su contenido no permite responder con suficiente fiabilidad. El asistente deberá indicar esta limitación.

En ambos casos podrá recurrir a sus conocimientos generales, diferenciándolos de la información documental.

La evaluación de la suficiencia del contexto corresponderá inicialmente al LLM. No se establecerá un umbral mínimo de puntuación de recuperación (similitud semántica, BM25 o RRF) para determinar automáticamente si los resultados son relevantes.

Esta decisión se validará mediante el sistema de evaluación, prestando especial atención a la capacidad del modelo para reconocer información insuficiente y diferenciar el conocimiento documental de sus conocimientos generales.

También se evaluará el comportamiento del sistema ante consultas con información disponible, parcialmente disponible y no disponible en la documentación.

### 7.4. Gestión del historial de conversación

El historial se incorporará directamente al prompt, sin utilizar una inferencia adicional para reformular o contextualizar la pregunta actual.

Se utilizará una estrategia de selección basada en tokens.

Criterios:

- La pregunta actual se incluirá siempre completa.
- Se incorporarán los intercambios anteriores empezando por los más recientes.
- Se conservarán los intercambios completos (pregunta y respuesta).
- No se recuperarán mensajes antiguos saltándose intercambios más recientes.
- El historial tendrá un presupuesto máximo inicial de 500 tokens.

El presupuesto inicial de 500 tokens se considerará un valor experimental. Su adecuación podrá evaluarse mediante la comparación de diferentes configuraciones de historial, analizando su impacto en la continuidad de las conversaciones y la calidad de las respuestas.

### 7.5. Gestión del contexto RAG

El contexto RAG tendrá un presupuesto máximo inicial de 2.500 tokens.

Después de la búsqueda híbrida, se seleccionarán los fragmentos más relevantes respetando los siguientes criterios:

- Se recuperarán inicialmente los 20 mejores candidatos de la búsqueda híbrida.
- Los candidatos conservarán el orden obtenido mediante RRF.
- Se utilizarán como máximo cinco fragmentos para construir el contexto.
- La selección respetará el presupuesto máximo de 2.500 tokens.

Si un fragmento no cabe completo en el presupuesto disponible, se intentará reducirlo respetando su estructura semántica.

Criterios de truncamiento:

- Código: conservar funciones, métodos y bloques completos siempre que sea posible.
- Documentación: conservar párrafos, listas y secciones completas siempre que sea posible.
- Si no se puede realizar un recorte coherente, se descartará el fragmento y se continuará con el siguiente candidato.

El objetivo es evitar cortes arbitrarios que puedan eliminar información necesaria para interpretar el contenido. Los límites iniciales de 2.500 tokens para el contexto RAG y un máximo de cinco fragmentos se considerarán parámetros experimentales.

Su adecuación se evaluará mediante el sistema definido en el apartado 11, analizando el impacto de diferentes presupuestos y cantidades de fragmentos sobre la calidad de la recuperación y las respuestas generadas.

Cualquier modificación de estos parámetros deberá considerar tanto los resultados de Retrieval como los de Generation y End-to-End.

#### Presupuesto global de contexto

El modelo generativo tendrá una longitud de contexto inicial de 4.096 tokens.

Los presupuestos de historial y contexto RAG son límites máximos, no cantidades que deban ocuparse obligatoriamente.

La construcción del prompt deberá respetar el límite global del modelo, teniendo en cuenta todos sus componentes:

- System Prompt e instrucciones del modo.
- Historial de conversación.
- Contexto RAG.
- Pregunta actual.
- Espacio reservado para la generación de la respuesta.

Por tanto, los límites de 500 tokens para el historial y 2.500 para el contexto RAG estarán subordinados al presupuesto global. Si no existe espacio suficiente, se reducirá el contexto incorporado respetando los criterios de selección establecidos.

### 7.6. Formato de los fragmentos recuperados

Cada fragmento incorporado al contexto tendrá un identificador temporal para permitir su referencia durante la generación de la respuesta.

Ejemplo para código:

    [DOCUMENT S1]
    Source: src/database/manager.py
    Type: code
    Language: python
    Parent: DatabaseManager
    Element: connect
    Lines: 15-32

    Content:
    ...

Para documentación, el formato podrá incluir la sección correspondiente en lugar de los metadatos específicos del código.

Los campos serán:

| Campo | Descripción |
|---|---|
| Identificador | Referencia temporal del fragmento (`S1`, `S2`, etc.). |
| Source | Ruta del archivo relativa a la raíz de ingesta. |
| Type | Tipo de contenido: `code` o `documentation`. |
| Language | Lenguaje de programación o formato del documento, cuando corresponda. |
| Parent | Clase, sección o elemento contenedor, cuando esté disponible. |
| Element | Función, método u otro elemento concreto, cuando esté disponible. |
| Lines | Rango de líneas original, cuando esté disponible. |
| Content | Contenido del fragmento. |

Estos campos se obtendrán de los metadatos persistentes de los chunks:

| Campo del contexto | Metadato persistente |
|---|---|
| Source | `source` |
| Type | `content_type` |
| Language | `language` |
| Parent | `parent` |
| Element | `section`, cuando identifique un elemento concreto de código. |
| Lines | `start_line` y `end_line` |
| Content | `content` |

En documentación, el metadato `section` podrá utilizarse para representar la sección correspondiente en el contexto.

Los identificadores temporales no sustituirán al `chunk_id` persistente almacenado en el sistema de recuperación.

Los metadatos opcionales se incluirán únicamente cuando estén disponibles y aporten información estructural.

### 7.7. Política de referencias

Las respuestas deberán utilizar referencias inline para identificar la procedencia de la información documental.

Cada referencia utilizará el identificador temporal del fragmento correspondiente.

Ejemplo:

    La conexión se establece mediante DatabaseManager,
    que utiliza un pool de conexiones [S1].

    Fuentes:
    [S1] src/database/manager.py (líneas 15-32)

El sistema deberá validar la integridad de las referencias generadas:

- Cada identificador citado deberá existir entre los fragmentos proporcionados al modelo.
- No se admitirán referencias a fragmentos inexistentes.
- La lista final de fuentes se construirá a partir de los fragmentos realmente citados.

Esta validación garantiza que las referencias apunten a fragmentos existentes, pero no verifica semánticamente que el contenido de cada fragmento respalde la afirmación asociada. La correspondencia entre las referencias y las afirmaciones realizadas se evaluará mediante la dimensión Citation Accuracy definida en el apartado 11.

La validación estructural de las referencias y la evaluación de su correspondencia semántica se considerarán comprobaciones independientes.

> **Estado (Fase 5):** implementado en `src/generation/` con Python puro. Detalle de lo realizado:
>
> - **Prompt:** el system prompt (bloque común más bloque del modo, 212-223 tokens) va en inglés y la respuesta se da en el idioma de la pregunta. El mensaje de usuario usa los delimitadores `<context>` y `<question>`; los fragmentos se formatean como `[DOCUMENT S#]` (7.6). El caso "sin resultados" lo detecta el código (marcador y nota en el mensaje) y el idioma lo fija `detect_language`, porque el modelo de 1,5B ignoraba esas reglas cuando solo estaban en el system prompt.
> - **Documentos como datos (7.3):** instrucción en el system prompt, recordatorio al final del mensaje de usuario y `sanitize`, que neutraliza delimitadores y elimina órdenes triviales dentro de los documentos. Es una defensa básica, no infalible.
> - **Historial (7.4) y contexto RAG (7.5):** selección por tokens (contados con el tokenizador del modelo en Transformers y estimados en Ollama); presupuestos de 500 y 2.500 tokens, máximo 5 fragmentos, subordinados al presupuesto global de 4.096 con 512 reservados para la respuesta. Bajo presión se recorta primero el contexto RAG y después el historial. El truncamiento estructural de un fragmento que no cabe no está implementado: se descarta y se prueba el siguiente.
> - **Referencias (7.7):** `citations.py` valida la existencia de los identificadores citados y construye la lista de fuentes con los fragmentos realmente citados. `GenerationResult.uncited` marca las respuestas con contexto que no citan ninguno. La validación semántica sigue pendiente (Fase 6).
> - **Limitaciones observadas:** en las pruebas con el índice real el modelo no citó fragmentos, no se abstuvo ante contexto irrelevante y en un caso copió el contexto en lugar de redactar (detalle en `PLAN_IMPLEMENTACION.md`). Esto pone a prueba la decisión de 7.3 de que el LLM juzgue la suficiencia del contexto sin umbral de puntuación, y se revisará con los resultados de la Fase 6.

## 8. Interfaz de usuario y comunicación con el sistema

### 8.1. Arquitectura de interacción

El sistema dispondrá inicialmente de una aplicación web independiente para interactuar con el asistente.

La arquitectura separará la interfaz de usuario, la API de comunicación y el motor RAG, evitando dependencias entre la lógica del sistema y los clientes que lo utilicen.

Se contemplan tres componentes principales:

- **Frontend:** aplicación web encargada de gestionar la interacción con el usuario.
- **Backend:** API responsable de gestionar las solicitudes, proyectos y conversaciones, así como coordinar el acceso al motor RAG.
- **Motor RAG:** componente independiente encargado de la ingesta, recuperación, selección de contexto y generación de respuestas. El reranking podrá incorporarse como etapa opcional futura.

### 8.2. Tecnologías seleccionadas

**Frontend: React + Vite**

Se utilizará React para desarrollar la interfaz de usuario y Vite como entorno de desarrollo y construcción.

La aplicación permitirá gestionar proyectos y conversaciones, enviar consultas al asistente y visualizar las respuestas generadas junto con sus referencias documentales.

**Backend: FastAPI**

Se utilizará FastAPI para implementar la API que permitirá la comunicación entre los clientes y el sistema.

Será responsable de gestionar las solicitudes, identificar los proyectos y conversaciones correspondientes y coordinar la ejecución del motor RAG.

**Comunicación: REST + Server-Sent Events (SSE)**

Se utilizará una API REST para las operaciones generales del sistema.

Para la generación de respuestas se utilizará Server-Sent Events (SSE), permitiendo transmitir progresivamente el contenido generado por el modelo al cliente.

**Implementado (#14):** `uv run servir` (FastAPI + uvicorn, `src/api/`) atiende en `127.0.0.1` las preguntas en streaming, los fragmentos, las dependencias de un archivo y el estado, sin páginas de documentación interactiva porque cargan archivos de internet. No concede permisos CORS: una web servida desde otro origen necesitará que se decida cómo llega a la API. Proyectos y conversaciones siguen pendientes.

### 8.3. Desacoplamiento e integración con clientes externos

La API se diseñará independientemente de la aplicación web, de manera que cualquier cliente compatible con sus contratos pueda utilizar el sistema.

Aunque inicialmente se desarrollará una aplicación web, la arquitectura permitirá incorporar posteriormente integraciones con entornos de desarrollo (IDE), como Visual Studio Code.

La API deberá admitir tanto consultas independientes como consultas acompañadas de contexto adicional proporcionado por el cliente.

Este contexto podrá incluir información del entorno de desarrollo, como archivos seleccionados, fragmentos de código o rutas del proyecto.

La implementación inicial se centrará en las consultas independientes. La incorporación de contexto externo se desarrollará cuando se aborde la integración con clientes adicionales.

### 8.4. Principios de diseño

La arquitectura seguirá los siguientes principios:

- **Independencia del cliente:** el backend no dependerá de ninguna interfaz concreta.
- **Desacoplamiento:** el motor RAG mantendrá su independencia respecto a FastAPI y React.
- **Contratos explícitos:** las operaciones de la API definirán formatos de entrada y salida bien establecidos.
- **Extensibilidad:** la incorporación de nuevos clientes no deberá requerir modificaciones en la lógica interna del motor RAG.
- **Ejecución local:** inicialmente, tanto el backend como los modelos y componentes del sistema se ejecutarán localmente.

La arquitectura resultante permitirá utilizar el mismo motor RAG desde diferentes interfaces sin duplicar su implementación.

### 8.5. Alcance de la v1: colección general y gestión de documentos

En la v1 el sistema trabajará con una única colección general: manuales de lenguajes de programación y guías de buenas prácticas. El código del proyecto en el que se esté trabajando no se ingiere: se lee en directo en cada petición, se busca en él por palabras (BM25, porque calcular embeddings de todo el proyecto costaría minutos por pregunta) y nunca se guarda en el índice. En Python, el programa (no el modelo) sigue sus `import` con el `ast` de la biblioteca estándar y añade las firmas de lo importado (`src/dependencies.py`). Los proyectos sirven para organizar las conversaciones y fijar el modo (`PROGRAMMER` o `CONSULTANT`, §7.1); los documentos por proyecto quedan para la v2.

La aplicación web incluirá una sección para añadir y quitar documentos de la colección, apoyada en endpoints de la API (subir o reemplazar, listar con su número de chunks y borrar). Condiciones de diseño:

- Cada fuente se guarda en su propia subcarpeta bajo la raíz de ingesta, porque `document_id` se deriva de la ruta relativa.
- La API es el único proceso que abre `VectorStore` (el modo local de Qdrant admite uno), y tras cada alta o baja se llama a `HybridRetriever.refresh()` antes de la siguiente búsqueda.
- La ingesta se ejecuta en segundo plano con estado de progreso: embeber en CPU cuesta unos 40 ms por chunk.
- Solo se ofrecen las extensiones con lector registrado, y el chunker por AST de la biblioteca cubre únicamente Python.
- `VectorStore.list_documents()` y `sync_library` (`src/sync.py`) ya cubren el listado y la actualización: los documentos cuyo archivo ya no existe se borran siempre, y `--prune` solo hace falta para borrar lo que tiene el índice cuando la carpeta falta, está vacía o no comparte ningún documento con él (protege de indexar otra carpeta por error).

**Implementado (#15):** `GET`, `PUT` y `DELETE` en `/api/documentos` (`src/api/library.py`); el formato está en el README. La subida es el archivo tal cual en el cuerpo de un `PUT`: no necesita dependencias y el navegador no deja que una página ajena lo envíe sin pedir permiso antes, que no se concede. La API no borra por su cuenta del índice los documentos cuyo archivo falta: los enseña y se quitan con `DELETE` (o con `scripts.ingest`, con el servidor cerrado).

## 9. Arquitectura general

El flujo principal del sistema será:

1. **Ingesta:** recepción de documentos y código fuente.
2. **Procesamiento:** extracción y normalización del contenido.
3. **Chunking:** división del contenido en fragmentos semánticamente coherentes.
4. **Embeddings:** generación de representaciones vectoriales.
5. **Indexación:** almacenamiento de vectores y metadatos en Qdrant.
6. **Retrieval:** recuperación híbrida de fragmentos relevantes.
7. **Selección de contexto:** selección de los fragmentos mejor posicionados por RRF dentro del presupuesto disponible.
8. **Generación:** incorporación del contexto seleccionado al prompt del LLM.
9. **Respuesta:** generación de una respuesta fundamentada en el contexto disponible.

## 10. Stack tecnológico consolidado

| Componente | Tecnología |
|---|---|
| Lenguaje | Python 3.11 |
| Gestión del entorno y dependencias | uv (`pyproject.toml` + `uv.lock`) |
| Framework RAG | Python propio (LangChain / LangGraph aplazado a fases futuras) |
| Deep Learning | PyTorch |
| Aceleración GPU | CUDA (runtime cu130 validado) |
| Cuantización | bitsandbytes (NF4, 4 bits) |
| Utilidades numéricas | NumPy |
| Inferencia LLM | Ollama (API local) o Hugging Face Transformers + Accelerate (streaming con `TextIteratorStreamer`) |
| Presupuestos de tokens | Con Transformers, tokenizador del modelo y plantilla de chat; con Ollama, estimación por exceso |
| Modelos locales | Carpeta `models/` (descarga automática la primera vez, carga con `local_files_only=True`) |
| Modelo generativo | Ollama con `qwen3.5:4b` por defecto; Transformers como alternativa (`config.toml`) |
| Cuantización LLM | bitsandbytes (NF4, 4 bits) |
| Ingesta PDF | pymupdf |
| Ingesta Office (`.docx`, `.pptx`) | python-docx + python-pptx |
| Ingesta HTML | BeautifulSoup |
| Ingesta Markdown | markdown-it-py |
| Análisis de código | Tree-sitter |
| Modelo de embeddings | `intfloat/multilingual-e5-small` |
| Biblioteca de embeddings | Sentence Transformers 6.2.0 |
| Ejecución de embeddings | PyTorch en CPU (configuración inicial) |
| Base de datos vectorial | Qdrant (modo local persistente, `qdrant-client` 1.20.0) |
| Búsqueda léxica | rank-bm25 (`BM25Okapi`; versión por registrar, ver `uv.lock`) |
| Fusión de resultados | Reciprocal Rank Fusion (RRF) |
| Reranking | No incluido inicialmente; etapa opcional futura |
| Evaluación | Implementación propia en `src/evaluation/` (métricas, dataset, runner); Ragas / DeepEval no incorporados |
| Backend API | FastAPI + uvicorn |
| Frontend | React + Vite |
| Comunicación | REST + Server-Sent Events (SSE) |


## 11. Estrategia de evaluación de la calidad del RAG

### 11.1. Objetivo

Se establecerá un sistema de evaluación que permita medir la calidad del RAG y validar experimentalmente las decisiones adoptadas en su diseño.

La evaluación cubrirá tres niveles independientes:

- **Retrieval:** capacidad del sistema para recuperar fragmentos relevantes.
- **Generation:** calidad de las respuestas generadas a partir del contexto recuperado.
- **End-to-End:** calidad del asistente en la resolución completa de las consultas.

Se combinarán métricas automáticas con evaluación humana para obtener resultados cuantitativos y cualitativos.

### 11.2. Conjunto de evaluación (Evaluation Dataset)

Se construirá un conjunto de preguntas elaboradas manualmente a partir de código fuente y documentación técnica.

Cada caso de evaluación contendrá:

| Campo | Descripción |
|---|---|
| `query` | Pregunta realizada al asistente. |
| `expected_answer` | Respuesta esperada o criterios para evaluar su corrección. |
| `relevant_chunks` | Fragmentos relevantes para responder, identificados mediante su `chunk_id` y grado de relevancia. |
| `answerable` | Indica si existe información documental suficiente para responder. |
| `category` | Categoría de la consulta. |

Los grados de relevancia de los fragmentos se establecerán inicialmente mediante la siguiente escala:

- **3:** fragmento directamente necesario para responder.
- **2:** fragmento que aporta información importante.
- **1:** fragmento relacionado, pero secundario.
- **0:** fragmento irrelevante.

El conjunto de evaluación será independiente de la implementación del RAG y podrá utilizarse para comparar diferentes configuraciones del sistema.

Se contemplarán preguntas sobre código, documentación, identificadores, consultas que combinen diferentes fuentes, preguntas ambiguas y consultas sin respuesta documental.

> **Estado (Fase 6):** dataset v1 en borrador (`tests/eval/dataset_v1.json`, versión `1.0-draft`): 35 preguntas (27 en español y 8 en inglés) y 112 anclas, sobre el corpus congelado de `tests/eval/corpus/`. Desviaciones respecto a esta sección:
>
> - `answerable` toma tres valores (`yes`, `partial`, `no`) para cubrir las tres situaciones de §11.4.
> - `relevant_chunks` se guarda como anclas `[source, start_line, end_line, chunk_prefix, grade]` y no como `chunk_id` fijos, porque el `chunk_id` depende del índice del chunk dentro del documento. El `chunk_id` se resuelve contra el volcado del índice (`scripts/dump_chunks.py`) y el prefijo detecta cualquier deriva (`scripts/check_dataset.py`).
> - Las preguntas dudosas llevan un campo `uncertain` con los prefijos de las anclas por revisar.
>
> Pendiente: revisión humana de los grados (14 preguntas con `uncertain`) y de las respuestas esperadas de las preguntas de código, y ampliar las consultas sin respuesta (hoy 3).

### 11.3. Evaluación de Retrieval

Se evaluará la capacidad de los distintos componentes de recuperación para encontrar y ordenar los fragmentos relevantes.

Se utilizarán inicialmente las siguientes métricas:

| Métrica | Objetivo |
|---|---|
| Recall@20 | Medir la proporción de fragmentos relevantes recuperados entre los 20 candidatos iniciales. |
| MRR@20 | Medir la posición del primer fragmento relevante. |
| nDCG@5 | Evaluar la calidad del ordenamiento de los cinco primeros resultados, considerando los grados de relevancia. |

Se podrá utilizar Precision@K como métrica complementaria para analizar la proporción de resultados relevantes entre los fragmentos recuperados.

La evaluación permitirá analizar las distintas etapas del proceso:

- Búsqueda semántica mediante Qdrant.
- Búsqueda léxica mediante BM25.
- Combinación de resultados mediante RRF.
- Posible incorporación futura de reranking.

El objetivo será identificar la aportación de cada componente y detectar posibles problemas de recuperación u ordenamiento.

> **Estado (Fase 6):** métricas implementadas en `src/evaluation/metrics.py` (Recall@K, Precision@K, MRR@K y nDCG@K; 14 pruebas superadas). Convenciones: nDCG con ganancia `2^grado - 1`; Precision@K divide siempre por K; una consulta sin fragmentos relevantes devuelve `None` y se excluye de las medias.
>
> **Línea base provisional** (`eval_20261129_174700_baseline`; dataset `1.0-draft` sin revisar; 32 consultas con fragmentos relevantes). Las diferencias entre modos son pequeñas y la muestra también, así que no son concluyentes:
>
> - Semántico: Recall@20 0,847; MRR@20 0,855; nDCG@5 0,594; Precision@5 0,400.
> - Léxico: Recall@20 0,814; MRR@20 0,726; nDCG@5 0,520; Precision@5 0,375.
> - Híbrido: Recall@20 0,881; MRR@20 0,875; nDCG@5 0,615; Precision@5 0,419.
> - Por categoría (nDCG@5), el híbrido es el mejor en identificadores (0,569) y en consultas ambiguas (solo 2), el léxico en código (0,644, 4 consultas) y el semántico en documentación (0,694, frente a 0,641 del híbrido), lo que sugiere probar un peso menor del BM25 en la fusión.
> - En el híbrido, las consultas sin ningún fragmento relevante en el top 5 son `q25` (consulta ambigua, puesto 9) y `q29` (parámetros del constructor de `HybridRetriever`, puesto 17).
> - "Relevante" incluye cualquier ancla con grado mayor que 0: falta comprobar con `scripts/inspect_eval.py` si el fragmento de grado 3 llega al top 5 (p. ej. `hybrid.py` en `q01`).

### 11.4. Evaluación de Generation

Se evaluará la calidad de las respuestas generadas por el LLM y su utilización del contexto recuperado.

Se contemplarán las siguientes dimensiones:

| Dimensión | Objetivo |
|---|---|
| Correctness | Evaluar la corrección de las respuestas. |
| Faithfulness | Comprobar que las afirmaciones están respaldadas por el contexto recuperado. |
| Answer Relevance | Evaluar si la respuesta resuelve la consulta planteada. |
| Citation Accuracy | Comprobar que las referencias respaldan las afirmaciones correspondientes. |
| Abstention | Evaluar si el modelo reconoce cuándo la información disponible es insuficiente. |

Se combinarán evaluadores automáticos con revisión humana. La corrección técnica y la correspondencia entre afirmaciones y fuentes requerirán especial atención durante la evaluación manual.

Se prestará especial atención al comportamiento del modelo ante tres situaciones:

- **Información disponible:** debe responder utilizando el contexto documental.
- **Información no disponible:** debe reconocer la insuficiencia de información documental y diferenciar los posibles complementos basados en conocimientos generales.
- **Información parcialmente disponible:** debe responder únicamente a las cuestiones que pueda justificar e identificar las limitaciones del contexto.

> **Estado (preguntas de programación, #13):** `scripts/run_programming_eval.py` mide con y sin manuales ejecutando el código generado (aciertos, tiempos, respuestas cortadas, citas, idioma y abstención estimada). Falta la medición completa.
>
> **Estado (Fase 6, pendiente):** primero comprobaciones automáticas, sin LLM-juez: tasa de respuestas con cita válida, referencias inválidas, abstención (alta en `no`, baja en `yes`), idioma, copia del contexto y caracteres CJK, separando el fallo de recuperación del de generación. Faithfulness y Citation Accuracy semántica se revisarán a mano sobre una muestra. Una prueba de humo tras la Fase 6.0 (4 consultas, índice de desarrollo desactualizado) reprodujo las limitaciones de la Fase 5; el detalle está en `PLAN_IMPLEMENTACION.md`.

### 11.5. Evaluación End-to-End

Se evaluará el comportamiento del sistema completo desde la recepción de la consulta hasta la generación de la respuesta.

Se analizarán las siguientes dimensiones:

- Corrección técnica de la respuesta.
- Utilidad para resolver la consulta.
- Uso adecuado de la información recuperada.
- Comportamiento ante preguntas sin respuesta documental.
- Integridad y precisión de las referencias.
- Consistencia entre diferentes ejecuciones.

La evaluación combinará resultados automáticos y revisión humana. Las métricas de cada dimensión se conservarán de forma independiente, evitando reducir la calidad global a una única puntuación.

### 11.6. Pipeline de evaluación

Se implementará un proceso de evaluación independiente del pipeline de producción.

Sus componentes serán:

1. **Evaluation Dataset:** conjunto de preguntas y resultados esperados.
2. **Evaluation Runner:** ejecutor encargado de lanzar las consultas contra una configuración determinada del sistema.
3. **Evaluation Metrics:** cálculo de las métricas de recuperación y evaluación de las respuestas.
4. **Evaluation Results:** almacenamiento de los resultados obtenidos.

Cada ejecución registrará, como mínimo:

- Identificador de la evaluación.
- Fecha de ejecución.
- Versión del dataset utilizado.
- Configuración del sistema evaluado.
- Resultados de las métricas.
- Resultados de la revisión humana, cuando exista.

Los resultados se almacenarán en formato JSON para facilitar su consulta y comparación entre diferentes ejecuciones.

> **Estado (Fase 6):** el Runner y las Metrics de Retrieval están implementados (`src/evaluation/runner.py`, `scripts/run_eval.py`) y guardan sus resultados en `tests/eval/results/`, con identificador, fecha, versión del dataset y configuración. Generation y End-to-End, pendientes.

### 11.7. Comparación de configuraciones

El sistema de evaluación permitirá comparar distintas configuraciones del RAG utilizando el mismo conjunto de preguntas.

Se podrán estudiar cambios en:

- Estrategias y parámetros de chunking.
- Modelos y configuraciones de embeddings.
- Búsqueda híbrida y combinación mediante RRF.
- Incorporación y configuración de una etapa de reranking.
- Estructura y contenido de los prompts.
- Presupuestos de historial y contexto RAG.
- Modelos generativos.

Para facilitar la interpretación de los resultados, los experimentos modificarán inicialmente una variable cada vez, manteniendo constantes el resto de los componentes.

Se conservarán los resultados anteriores para identificar mejoras, regresiones y posibles cambios en el comportamiento del sistema.

### 11.8. Tecnologías de evaluación

Inicialmente se priorizarán implementaciones propias para las métricas de recuperación y la gestión de los resultados.

No se incorporará obligatoriamente un framework externo de evaluación. Se podrán estudiar herramientas como Ragas o DeepEval para complementar la evaluación de generación cuando sea necesario.

La revisión humana se mantendrá como parte de la estrategia, especialmente para evaluar la corrección técnica, la utilidad de las respuestas y la correspondencia entre afirmaciones y fuentes.

La estrategia de evaluación permitirá validar progresivamente las decisiones arquitectónicas y ajustar los parámetros del RAG en función de los resultados experimentales.

## 12. Decisiones pendientes

Las siguientes cuestiones deberán resolverse mediante pruebas y evaluación:

- Revisar y ampliar el dataset v1 (borrador de 35 preguntas): validar los grados de las preguntas marcadas como `uncertain`, revisar las respuestas esperadas de las preguntas de código, ampliar las consultas sin respuesta (hoy 3) y añadir manuales reales al corpus.
- Validar la calidad de recuperación de `intfloat/multilingual-e5-small` frente a BM25 y frente a la búsqueda híbrida: hay una línea base provisional (§11.3); falta repetirla con el dataset revisado y comprobar que dos ejecuciones dan las mismas métricas.
- Registrar formalmente la validación de calidad de `intfloat/multilingual-e5-small` prevista al cerrar la Fase 3 (consultas, aciertos en el top 5, casos fallidos): cubierta de forma provisional por la línea base de la Fase 6.
- Ajustar los parámetros de chunking y recuperación a partir de las métricas obtenidas.
- Evaluar si la búsqueda híbrida necesita una etapa de reranking. No se seleccionará un modelo de reranking hasta que exista evidencia de que aporta una mejora suficiente.
- Medir las limitaciones del generador observadas en la Fase 5: citas ausentes, abstención ante contexto irrelevante, copia del contexto, idioma y resistencia a inyecciones. Si el modelo de 1,5B no es aceptable, comparar un generador mayor en NF4 (variando solo el modelo) comprobando antes su encaje en 4 GB de VRAM.
- Valorar un umbral mínimo de relevancia de recuperación (hoy descartado en 7.3) si la abstención del LLM resulta insuficiente. Datos iniciales: la puntuación media del primer resultado semántico apenas separa las consultas sin respuesta de las que la tienen (0,844 frente a 0,880) y la del híbrido (RRF) no aporta información; con solo 3 consultas `no` no es concluyente. Hacen falta más consultas sin respuesta y mirar la distribución por consulta.
- Estudiar por qué una consulta por identificador ("¿Qué hace HybridRetriever?") trajo solo fragmentos de documentación y ningún fragmento de `hybrid.py`. Tras la Fase 6.0 se repitió en la prueba de humo de generación (los 5 fragmentos eran `.md`). En la línea base, `q01` tiene un relevante en el top 5 en semántico e híbrido, pero "relevante" incluye documentación: falta comprobar con `scripts/inspect_eval.py` la posición del fragmento de grado 3.
- Ajustar con la evaluación los presupuestos de la Fase 5: 512 tokens de respuesta, 500 de historial, 2.500 de contexto RAG y máximo de 5 fragmentos.
- Medir los defectos de chunking observados en el volcado (títulos como chunks de una línea, `section` casi vacío en los `.md`, chunks de clase solapados con los de sus métodos) y decidir con datos si se modifica el chunker.
- Reconstruir el índice de desarrollo con los documentos actuales (el usado en la última prueba de humo contenía versiones antiguas) y confirmar la suite de pruebas completa tras la Fase 6.0.
- Elegir los manuales de la colección general (lenguaje, formato, idioma y licencia) y medir la escala con miles de chunks.
- Registrar la versión exacta de `transformers` y `accelerate` (ver `uv.lock`).
- Reconsiderar LangChain / LangGraph cuando se aborden flujos con estado (user stories, programación orientada a modelos, comportamiento agéntico).

Resuelto: los límites prácticos de contexto y generación del modelo generativo se evaluaron en la Fase 0 (ver sección 2.3). Queda pendiente únicamente contrastarlos con consultas RAG representativas durante la evaluación.

Resuelto en la Fase 3: la integración de Qdrant en modo local (que requirió `qdrant-client` 1.20.0 y declarar el índice de PyTorch como `explicit`), el formato del payload basado en el `Chunk` real y la política de reindexación (UUID determinista y borrado por documento).

Resuelto en la Fase 4: tokenización de BM25 para código, consistencia de los filtros entre Qdrant y BM25, invalidación del índice léxico (`refresh()` y comprobación perezosa por `count()`) y deduplicación por `chunk_id`.

Resuelto en la Fase 6 (hasta ahora): rutas relativas en `source` y `document_id` (normalizadas en `IngestionPipeline` con `base_dir`), registro de lectores en `build_default_pipeline()`, corpus de evaluación congelado con índice propio, formato del dataset (anclas en lugar de `chunk_id` fijos) y primera medición de la recuperación (línea base provisional).

Resuelto en la Fase 5: presupuestos medidos con el tokenizador de Qwen y la plantilla de chat (con Ollama, estimados), orden de recorte bajo el presupuesto global, referencias temporales `S#` con validación estructural, saneamiento de delimitadores y órdenes triviales, tratamiento en código de los casos "sin resultados" e idioma, carga local de los modelos desde `models/` y tiempo de embeddings en CPU (7,1 s para 180 chunks) y chunks sobre 512 tokens (2 de 180) del corpus de prueba.

Las pruebas técnicas de carga e inferencia de los modelos anteriores se conservan como evidencia experimental, pero no implican que esos modelos formen parte de la configuración inicial seleccionada.

## 13. Estado de implementación

| Fase | Componente | Estado |
|---|---|---|
| 0 | Entorno, GPU y arquitectura de modelos | Completada |
| 1 | Ingesta documental | Completada |
| 2 | Procesamiento y chunking | Completada |
| 3 | Embeddings e indexación (Qdrant) | Completada |
| 4 | Recuperación y fusión (BM25 + RRF) | Completada |
| 5 | Generación y gestión del contexto | Completada |
| 6 | Evaluación | En curso |
| 7 | API backend (FastAPI) | En curso |
| 8 | Interfaz web (React + Vite) | Pendiente |

El detalle de cada fase se mantiene en `PLAN_IMPLEMENTACION.md`.

La Fase 6 está en curso: están hechos los identificadores estables, el corpus congelado, el dataset v1 (borrador), las métricas, el runner de recuperación y una línea base provisional. Quedan la revisión del dataset, la evaluación de la generación y los experimentos de una variable.
