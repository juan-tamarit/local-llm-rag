"""Descarga por adelantado los modelos que falten, para poder trabajar sin conexión."""
from src.model_paths import generator_model, local_model_path

for model_name in (generator_model(), "intfloat/multilingual-e5-small"):
    print(model_name, "->", local_model_path(model_name))
