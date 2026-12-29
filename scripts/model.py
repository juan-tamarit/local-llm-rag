"""Enseña el modelo en uso y los instalados, o cambia de modelo.

    uv run python -m scripts.model
    uv run python -m scripts.model qwen2.5-coder:3b
    uv run python -m scripts.model Qwen/Qwen2.5-Coder-1.5B-Instruct --motor transformers
"""
import argparse
import sys

from src.model_choice import installed_models, is_same_model, set_model
from src.model_paths import ENGINES, generator_engine, generator_model


def show(engine: str | None) -> None:
    current_engine, current = generator_engine(), generator_model()
    print(f"Modelo en uso: {current} (motor {current_engine})")
    engine = engine or current_engine
    print(f"Instalados para {engine}:")
    models = installed_models(engine)
    for model in models:
        in_use = engine == current_engine and is_same_model(model.name, current)
        mark = "*" if in_use else " "
        print(f" {mark} {model.name}  {model.size / 1e9:.1f} GB")
    if not models:
        print("   ninguno")


class Progress:
    """Una línea por paso, que se reescribe mientras avanza."""

    def __init__(self):
        self.status = None

    def __call__(self, status: str, completed: int | None, total: int | None) -> None:
        if self.status is not None and status != self.status:
            print()
        self.status = status
        advance = f"  {(completed or 0) / total:.0%} de {total / 1e9:.1f} GB" if total else ""
        print(f"\r{status}{advance}", end="", flush=True)

    def close(self) -> None:
        if self.status is not None:
            print(flush=True)  # antes del error, que sale por stderr


def change(name: str, engine: str | None) -> None:
    progress = Progress()
    try:
        set_model(name, engine, progress)
    finally:
        progress.close()
    print(f"Modelo en uso: {generator_model()} (motor {generator_engine()})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="scripts.model", description=__doc__.splitlines()[0])
    parser.add_argument("modelo", nargs="?", help="modelo al que cambiar; se descarga si falta")
    parser.add_argument("--motor", choices=ENGINES, help="cambiar también de motor")
    args = parser.parse_args(argv)
    try:
        if args.modelo is None:
            show(args.motor)
        else:
            change(args.modelo, args.motor)
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        sys.exit("\nCancelado: se mantiene el modelo anterior.")


if __name__ == "__main__":
    main()
