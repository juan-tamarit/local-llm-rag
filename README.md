# Local LLM & RAG

Asistente de programación basado en un modelo de lenguaje ejecutado
localmente y complementado con un sistema Retrieval-Augmented Generation
(RAG). El sistema permite consultar documentación técnica y código
fuente propios para generar respuestas fundamentadas en ese contenido.

## Documentación del proyecto

La documentación se divide en tres documentos, cada uno con una
responsabilidad concreta:

-   **[Plan de implementación](PLAN_IMPLEMENTACION.md):** define las
    fases de desarrollo y el orden en el que deben abordarse.
-   **[Arquitectura](ARQUITECTURA.md):** describe la organización del
    sistema, sus componentes y las relaciones entre ellos.
-   **[Stack tecnológico](TECH_STACK.md):** recoge las tecnologías,
    modelos, bibliotecas y decisiones técnicas del proyecto.

El plan indica qué construir a continuación; la arquitectura, dónde
encaja cada componente; y el stack, qué tecnologías utilizar. Estos
documentos deben mantenerse coordinados cuando cambien las decisiones
del proyecto.

## Objetivo

Construir un asistente técnico local capaz de:

-   Ingerir documentación y código fuente.
-   Procesar el contenido preservando su estructura y procedencia.
-   Recuperar información mediante búsqueda semántica y léxica.
-   Reordenar los resultados mediante reranking.
-   Generar respuestas utilizando el contexto recuperado y el modelo
    local.
-   Evaluar la calidad del sistema de recuperación y generación.

## Principios

-   **Local first:** ejecución local de modelos y procesamiento.
-   **Open source:** priorizar tecnologías y bibliotecas de código
    abierto.
-   **Modularidad:** separar ingesta, procesamiento, recuperación,
    generación e interfaz.
-   **Desacoplamiento:** mantener el motor RAG independiente de la API y
    de los clientes.
-   **Control:** evitar abstracciones innecesarias que oculten el
    funcionamiento del sistema.
-   **Especialización:** optimizar la recuperación para código fuente y
    documentación técnica.

## Arquitectura de interacción

El sistema se organiza en tres componentes principales:

-   **Motor RAG:** ingesta, procesamiento, indexación, recuperación y
    generación.
-   **Backend:** API para gestionar solicitudes y coordinar el acceso al
    motor.
-   **Frontend:** aplicación web para gestionar proyectos y
    conversaciones e interactuar con el asistente.

La interfaz se comunica con el backend mediante REST y Server-Sent
Events (SSE). El backend debe poder utilizarse desde otros clientes sin
depender del frontend.

## Instalación y elección del modelo

``` bash
git clone https://github.com/juan-tamarit/local-llm-rag.git
cd local-llm-rag
uv sync
```

Las respuestas las genera por defecto [Ollama](https://ollama.com), con o sin
gráfica. Instálalo, déjalo abierto y descarga el modelo:

``` bash
ollama pull qwen3.5:4b
```

El modelo de embeddings se guarda en `models/`, dentro del repositorio, y se
descarga la primera vez que se usa; después ya no hace falta conexión. Para
descargar por adelantado lo que vaya en `models/`:
`uv run python -m scripts.download_models`.

Para ver qué modelo se usa y cuáles tienes instalados, con su tamaño, y para
cambiar a otro (se descarga si falta):

``` bash
uv run python -m scripts.model
uv run python -m scripts.model qwen2.5-coder:3b
```

La elección se guarda en `config.local.toml`, en la raíz, que solo afecta a tu
ordenador. También puedes editarlo a mano; cada ajuste que no pongas se toma de
`config.toml`, y lo que esté mal escrito se avisa:

``` toml
[modelos]
generador = "qwen2.5-coder:3b"
contexto = 4096    # tokens que el modelo lee y escribe
respuesta = 512    # parte de ese límite reservada a la respuesta
```

Si una respuesta se corta al llegar a `respuesta`, se avisa al final.

El generador también puede ejecutarse con Transformers, que necesita una gráfica
NVIDIA con memoria suficiente. Cambia a la vez el motor y el modelo, porque cada
motor nombra los modelos a su manera:

``` bash
uv run python -m scripts.model Qwen/Qwen2.5-Coder-1.5B-Instruct --motor transformers
```

o, a mano:

``` toml
[modelos]
motor = "transformers"
generador = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
```

Con Transformers sirven los modelos de chat de Hugging Face cuya plantilla admita
mensajes de sistema, como los Qwen, con pesos `.safetensors` o `.bin` (los que
solo traen GGUF se rechazan). Se descargan en `models/`.

## Actualizar la biblioteca

Copia tus documentos en `data/documents/`, mejor con una subcarpeta por fuente, y
ejecuta:

``` bash
uv run python -m scripts.ingest
```

Repite la orden cuando añadas, cambies o quites documentos: solo se procesa lo
nuevo o modificado y lo que borres desaparece de las respuestas. Si interrumpes la
ejecución, la siguiente termina el trabajo. Se omiten los formatos sin lector y las
carpetas ocultas, de entornos, dependencias y cachés; los archivos que no se puedan
leer se listan al final.

Tras actualizar el programa, si ha cambiado cómo se leen o trocean los documentos, se
vuelven a procesar todos una vez: con esta orden o, con la API, al arrancar `servir`.

Si la carpeta no existe, está vacía o es otra (ningún documento del índice está en
ella), el índice no se toca. Para borrar a propósito lo que tenía, añade `--prune`.

Pruebas: `uv run python -m pytest -q`. La primera vez descargan el modelo de
embeddings (unos 920 MB).

## Preguntar desde la terminal

Con los documentos ya indexados:

``` bash
uv run preguntar "¿Cómo se calcula el descuento?"
uv run preguntar "Escribe una prueba del descuento" --modo programador
uv run preguntar "¿Cómo se calcula el descuento?" --fragmentos
```

La respuesta se escribe según se genera y acaba con las fuentes citadas (archivo y
líneas); si no cita ninguna, se avisa. `--modo` elige `consultor` (por defecto) o
`programador`. Con `--fragmentos` solo se enseña lo que encuentra la búsqueda, sin
usar el modelo: sirve para saber si un fallo es de la búsqueda o de la respuesta.

Desde cualquier otra carpeta, indica dónde está el proyecto:
`uv run --project C:/ruta/local-llm-rag preguntar "..."`.

### Sobre tu proyecto

Desde la carpeta de un proyecto de Python, TypeScript o JavaScript (React incluido), añade `--proyecto` (no hace falta indexar
nada, ni siquiera los manuales):

``` bash
uv run --project C:/ruta/local-llm-rag preguntar "¿Cómo se calcula el descuento?" --proyecto
uv run --project C:/ruta/local-llm-rag preguntar "¿Qué hace?" --archivo tienda/precios.py
```

`--proyecto` admite otra carpeta (`--proyecto C:/ruta/proyecto`); escribe la
pregunta antes. `--archivo` indica sobre qué archivo preguntas. En las fuentes se
distingue `proyecto:` de `manual:`.

- El código se lee en cada pregunta y no se guarda: lo que acabas de guardar ya cuenta.
- Se buscan los archivos `.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.md` y `.toml` (no los
  `.min.js`); con `--archivo`, cualquier archivo de texto. `node_modules` no se lee.
- La búsqueda en el proyecto es por palabras: usa nombres que aparezcan en el código
  o en sus comentarios.
- En un repositorio git se leen los archivos versionados y los nuevos no ignorados;
  fuera de git se omiten las carpetas ocultas, de entornos, dependencias y cachés.
  Los repositorios que haya dentro (submódulos incluidos) se leen según su propio git.
  Con `--archivo` puedes pedir un archivo ignorado por git.
- Los secretos **se reconocen por el nombre**, no por lo que contienen, así que no es una
  garantía. No se leen, aunque los indiques o estén versionados: `.env` y sus variantes,
  claves y certificados (también cualquier archivo con una clave privada dentro),
  `.netrc`, `.npmrc`, `.pypirc`, `.htpasswd`, `*.tfvars`, `.docker/config.json`; las
  carpetas `.git`, `.ssh`, `.aws`, `.gnupg`, `.kube` y `secrets`; `secrets.*` y
  `credentials.*`; y los archivos que no sean de Python, JavaScript o TypeScript con
  `secret` o `credential` como palabra del nombre (`credentials-prod.toml`). En cambio,
  `credentials_form.py` se lee, y un secreto escrito dentro del código también.
- Tampoco se leen enlaces que salgan de la carpeta, binarios ni archivos de más de 300 KB.

Cuando el código preguntado importa algo de otro archivo del proyecto, el asistente
recibe además los nombres de lo que importa de fuera del proyecto, que no se lee, y
las firmas y descripciones de lo que usa (el código entero solo si sobra sitio).
Entran después del código preguntado, sin quitarle sitio. Cuando no se puede saber
con seguridad a qué se refiere un nombre (dos definiciones posibles, `@overload`,
`import *` de algo externo o de un archivo que no se lee) no se enseña ninguna firma.

Para ver de qué depende un archivo y quién depende de él, sin usar el modelo, desde
la carpeta del proyecto:

``` bash
uv run --project C:/ruta/local-llm-rag dependencias tienda/precios.py
```

`--profundidad 1` deja solo lo directo y `--proyecto` indica otra carpeta. Se leen
los `import` del código, sin ejecutarlo: no se ven los que se arman al vuelo
(`importlib`) ni se cuenta el `__init__.py` que Python ejecuta de paso al importar un
submódulo.

Un `import` se busca en la carpeta del código, en las de más arriba y en el `src` más
cercano, porque según cómo se ejecute el programa vale uno u otro:

- Si solo uno de esos sitios tiene lo que se pide (el submódulo, los nombres que se
  importan o usan), se sigue ese.
- Si lo tienen varios, o hay un archivo con ese nombre que no lo tiene, se nombra como
  dudoso y no se sigue: podría ser una biblioteca que se llama igual (`redis.py` junto a
  `from redis import Redis`).
- Solo se dice que algo no existe si se busca en un sitio seguro: la raíz del proyecto, un
  paquete de `src` importado desde fuera de `src` o desde él mismo, o un `import`
  relativo.
- Un archivo que se llama como un módulo estándar (`logging.py`) solo se da por bueno si
  está en la raíz; en otra carpeta es dudoso, y dentro de un paquete se entiende que se
  importa el estándar.

Queda un caso que no se distingue: si una biblioteca y un archivo de esos sitios se llaman
igual y los dos tienen lo que se pide, se sigue el del proyecto.

En TypeScript y JavaScript es igual (`dependencias src/carrito.tsx`). Se siguen `import`,
`export … from`, y `import()` y `require` con el texto escrito tal cual; los relativos,
con o sin extensión (`./precios.js` puede ser `precios.ts`), los `index` y los alias de
`paths` y `baseUrl` del `tsconfig.json` o `jsconfig.json` más cercano (con `extends` relativo
y, si no tiene alias propios, los de sus `references`). Los `.json` del proyecto se leen
para esto, con las mismas reglas que el resto, solo cuando lo preguntado es TypeScript o
JavaScript, y no se busca en ellos.

- Se nombra como dudoso, sin seguirlo: un `import` con `?` (`logo.svg?react`), un alias que
  no lleva a ningún archivo o que no se puede saber (tsconfig roto, o que hereda de fuera de
  la carpeta), un paquete del propio proyecto importado por su nombre, `#…`, `/…`, y `./a`
  cuando hay a la vez `a.ts` y `a.js`.
- De un `import` relativo solo se dice que no existe si en su carpeta no hay nada que empiece
  por ese nombre y ningún tsconfig puede llevarlo a otro sitio (`rootDirs`, `moduleSuffixes`
  o uno que no se puede leer). Para saberlo se miran los nombres de las carpetas del proyecto,
  sin seguir enlaces.
- No se siguen los `.mjs`, `.cjs`, `.mts` ni `.cts`, ni los alias definidos solo en la
  configuración de Vite o Webpack.
- No se enseña la firma de lo que llega por un archivo con errores de sintaxis, de un
  `export default` envuelto en algo que no sea `memo` o `forwardRef`, ni de un nombre que
  donde se usa está tapado por uno local.
- Hay código correcto que el analizador no entiende, como un `&` suelto en el texto o en un
  atributo de JSX (`Tom & Jerry`): de ese archivo se avisa que no se puede analizar entero y
  no se enseñan firmas de lo que define.

La salida es UTF-8. Si en Windows PowerShell 5.1 la rediriges o la encadenas y los
acentos salen mal, ejecuta antes `[Console]::OutputEncoding = [Text.Encoding]::UTF8`.

## Cambiar un archivo

Desde la carpeta del proyecto, indica el archivo y qué quieres cambiar:

``` bash
uv run --project C:/ruta/local-llm-rag cambiar tienda/precios.py "lanza ValueError si el precio es negativo"
```

Se enseñan las diferencias y **no se escribe nada** hasta que contestas `s` o `si`.
Intro, cualquier otra respuesta, Ctrl+C o no estar en una terminal (entrada o
salida redirigidas) dejan el archivo como estaba; no hay opción para saltarse la
pregunta. `--proyecto` indica otra carpeta. Sirve para cambios pequeños y en un
solo sitio: el modelo se equivoca, así que lee las diferencias.

- No se aplica, y se explica, si el fragmento que el modelo quiere cambiar no está
  o está repetido, la propuesta no cambia nada, está mal formada o cortada, o el
  archivo ha cambiado desde que se leyó.
- El archivo tiene que caber entero en `contexto`; nunca se propone sobre un trozo.
- En Python, si el resultado no compila se avisa antes de preguntar (se compila sin
  ejecutarlo, con la versión de Python de esta herramienta).
- Los caracteres que no se ven o mueven el cursor salen como `⟨U+202E⟩`; en las
  líneas cambiadas, el tabulador sale como `⇥` y los espacios del final como `·`.
- Solo archivos UTF-8 (con o sin BOM). Se conservan los saltos de línea, el salto
  final, los permisos y los bytes de las líneas que no cambian. La escritura es de
  una vez: o queda el archivo nuevo o queda el anterior.
- No se escribe fuera del proyecto, en secretos (los mismos que no se leen), a
  través de enlaces, en archivos de solo lectura o con varios nombres (enlaces
  duros), ni en rutas de red (tampoco unidades de red). Tampoco se escribe si
  alguna carpeta de la ruta completa es de secretos (`.ssh`, `secrets`… y, para lo
  que no es código, `credentials`), aunque ejecutes la orden desde dentro.
- Un archivo que git ignora se puede cambiar, pero se avisa: git no podrá
  devolverte lo que había.
- El aviso solo sale con lo ignorado: tampoco podrás recuperar con git un archivo
  nuevo sin añadir ni los cambios sin confirmar.
- En Windows, al sustituir el archivo se pierden sus flujos alternativos y el
  atributo de comprimido.

## Preguntar desde otros programas (API local)

``` bash
uv run servir                 # http://127.0.0.1:8000; --puerto, --index-dir y --documentos lo cambian
```

Solo escucha en este ordenador y rechaza las peticiones de páginas web ajenas. Mientras
está abierto usa él el índice (desde la primera pregunta o gestión de documentos, o desde
el arranque si hay documentos por procesar): ciérralo (Ctrl+C) antes de usar `preguntar` o
`scripts.ingest` con los mismos manuales.

| Petición | Qué hace |
|---|---|
| `GET /api/estado` | `{"motor", "modelo", "disponible", "detalle"}`: el modelo configurado, si se le puede preguntar y, en `detalle`, lo que conviene saber |
| `POST /api/fragmentos` | Lo que encuentra la búsqueda, sin usar el modelo: `{"fragmentos": [{"archivo", "linea_inicial", "linea_final", "origen", "texto"}], "avisos": []}` |
| `POST /api/preguntar` | La respuesta según se escribe, como Server-Sent Events |
| `POST /api/dependencias` | De qué depende un archivo del proyecto y quién depende de él, sin usar el modelo ni el índice |
| `GET`, `PUT` y `DELETE` en `/api/documentos` | Ver, subir y quitar documentos de la biblioteca |

Todos los `POST` van como `application/json`. `preguntar` y `fragmentos` reciben:

``` json
{
  "pregunta": "¿Cómo se calcula el descuento?",
  "modo": "consultor",
  "proyecto": "C:/ruta/proyecto",
  "archivo": "tienda/precios.py",
  "historial": [{"pregunta": "...", "respuesta": "..."}]
}
```

Solo `pregunta` es obligatoria. `proyecto` es la ruta completa de la carpeta y se lee
con las mismas reglas que en la terminal; `archivo` necesita `proyecto`. Del historial
entran los intercambios más recientes que quepan.

`preguntar` emite estos eventos, cada uno con un JSON en `data`:

| Evento | Datos | Cuándo |
|---|---|---|
| `aviso` | `{"texto"}` | Algo que conviene contar: sin manuales, sin fuentes, respuesta cortada, hay otra pregunta en marcha… |
| `token` | `{"texto"}` | Cada trozo de la respuesta |
| `fin` | `{"respuesta", "fuentes": [{"ref", "archivo", "linea_inicial", "linea_final", "origen"}]}` | No queda nada más; si antes hay un aviso de respuesta incompleta, el modelo llegó a su límite (`respuesta` en la configuración) |
| `error` | `{"mensaje"}` | No se puede seguir; lo recibido hasta entonces está incompleto |

`dependencias` recibe `{"proyecto", "archivo", "profundidad"}` (los dos primeros,
obligatorios; `profundidad`, 1 o más, y sin ella se siguen todos los saltos) y devuelve lo
mismo que enseña la orden `dependencias`:

``` json
{
  "archivo": "tienda/precios.py",
  "depende_de": [{"archivo": "tienda/iva.py", "distancia": 1}],
  "dependen_de_el": [{"archivo": "tienda/pedidos.py", "distancia": 1}],
  "externas": ["requests"],
  "sin_resolver": [],
  "dudosas": [],
  "no_se_leen": [],
  "avisos": []
}
```

`origen` es `manual` o `proyecto`. Lo que está mal en la petición (pregunta vacía, carpeta
o archivo que no valen) se responde antes de empezar, con el código 400 y `{"error"}`; las
demás negativas (403, 404, 409, 413, 415…) llevan la misma forma. El cuerpo puede ocupar hasta 2 MB
(los documentos, hasta 50 MB).
Las preguntas se contestan de una en una y por orden de llegada; si cortas la conexión, el
modelo deja de generar. Si cierras el servidor con una respuesta a medias, espera 3 segundos
y la acaba con un `error`.

### Documentos

| Petición | Qué hace |
|---|---|
| `GET /api/documentos` | `{"documentos": [{"archivo", "estado", "bytes", "fragmentos", "motivo", "modificable"}]}` |
| `PUT /api/documentos/<ruta>` | Sube un documento: el cuerpo es el archivo tal cual. Responde 202 `{"archivo", "estado": "pendiente"}` |
| `PUT /api/documentos/<ruta>?sustituir=true` | Lo mismo, sustituyendo el que haya; sin ello, 409 |
| `DELETE /api/documentos/<ruta>` | Borra el archivo de la biblioteca y sus fragmentos. Responde `{"archivo"}` |

``` bash
curl -T apuntes.md http://127.0.0.1:8000/api/documentos/apuntes/apuntes.md
```

`<ruta>` es relativa a `data/documents/`, con `/` para las subcarpetas (y los espacios y
acentos codificados como en cualquier URL). Se admiten los formatos con lector (`.py`,
`.md`, `.markdown`, `.html`, `.htm`, `.docx`, `.pptx`, `.pdf`). No se admiten nombres que
Windows no permita, carpetas que la ingesta se salta, enlaces, ni escribir un nombre que ya
existe con otras mayúsculas. Lo de `manuales/` (y cualquier carpeta de manuales
descargados) se lista con `"modificable": false` y no se sube ni se quita suelto: rompería
su actualización. Si falta el archivo de uno ya indexado, sí se puede quitar.

`estado` es `pendiente`, `procesando`, `listo` o `error` (con `motivo`); `fragmentos` es lo
que hay ahora en las búsquedas y `bytes`, lo que ocupa el archivo. Se procesa de un
documento en uno, en segundo plano, y mientras tanto se puede preguntar. Los fragmentos se
guardan por tandas: mientras se guarda un documento (unos 5 ms por fragmento) no se busca en
él, tampoco en su versión anterior, y al quitar uno grande deja de buscarse enseguida y se
borra en segundo plano. Un archivo vacío se rechaza con 400. Si una versión nueva no se puede
leer, se conserva la anterior en las búsquedas (una sin texto sí la quita). Si el modelo de
embeddings no carga (por ejemplo, sin conexión la primera vez), quedan en `pendiente`, con el
motivo, y se reintentan al pedir la lista. Lo que quede a medias al cerrar el servidor se
retoma al arrancarlo, y también se procesa lo que copies a mano en la carpeta. Si borras a
mano un archivo, aparece en `error` hasta que lo quites con `DELETE`.

## Medir un modelo

Para saber si el modelo configurado es suficiente para trabajar, se le hacen 27
preguntas propias (Python, SQL, arreglar o ampliar código de varios archivos y
cuatro sobre cosas inventadas) con y sin manuales:

``` bash
uv run python -m scripts.run_programming_eval --index-dir data/indexes/qdrant_db
```

`--index-dir` es el índice con los manuales; sin él solo se mide «sin manuales»
y el informe lo dice. Puede tardar horas en un ordenador sin gráfica. Si la
interrumpes, la misma orden continúa donde se quedó; lo que dependa de un prompt,
unos manuales o unas preguntas que hayan cambiado se avisa y se repite; lo demás
se vuelve a corregir sin preguntar otra vez al modelo. Con
`--ids py-01 sql-01` se prueban unas pocas. El informe (`.md`) y cada respuesta
(`.json`) quedan en `tests/eval/results/`; las mediciones con `--ids` o sin
manuales tienen su propio informe y no pisan el completo.

> **Aviso: se ejecuta en tu ordenador el código que genera el modelo.** Cada
> respuesta se prueba en un proceso aparte, en una carpeta temporal, con límite
> de tiempo (10 s, que mata también a los procesos que lance; en Linux y macOS, no
> a los que abran su propia sesión), memoria limitada (en Windows) y sin tus
> variables de entorno. **No es un entorno aislado:** ese
> código tiene tus permisos, así que puede leer, cambiar o borrar tus archivos y
> usar la red. Si no te fías del modelo, mide en una máquina virtual.

## Estado del desarrollo

El diseño inicial del stack, la arquitectura y el orden de
implementación están documentados. El desarrollo debe continuar
siguiendo las fases definidas en
[PLAN_IMPLEMENTACION.md](PLAN_IMPLEMENTACION.md).
