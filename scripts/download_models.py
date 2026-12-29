"""Descarga por adelantado los modelos que falten, para poder trabajar sin conexión."""
from src.model_paths import (EMBEDDING_MODEL, generator_engine, generator_model,
                             local_model_path)

model_names = [EMBEDDING_MODEL]
# Los modelos de Ollama los guarda Ollama, no models/.
if generator_engine() == "transformers":
    model_names.insert(0, generator_model())
for model_name in model_names:
    print(model_name, "->", local_model_path(model_name))
