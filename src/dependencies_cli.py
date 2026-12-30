"""De qué depende un archivo del proyecto y quién depende de él, sin usar el modelo."""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from src.dependencies import DependencyGraph, Imports
from src.project import CONFIG_EXTENSIONS, read_files, resolve_file
from src.typescript_dependencies import TypeScriptGraph
from src.typescript_splitter import SCRIPT_EXTENSIONS


@dataclass
class Report:
    """Todo lo que se sabe de las dependencias de un archivo."""
    file: str
    dependencies: list[tuple[str, int]]  # (archivo, a cuántos saltos)
    dependents: list[tuple[str, int]]
    direct: Imports
    notices: list[str]


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="dependencias", description=__doc__)
    parser.add_argument("archivo", type=Path, help="archivo .py, .ts, .tsx, .js o .jsx del proyecto")
    parser.add_argument("--proyecto", type=Path, default=Path("."), metavar="CARPETA",
                        help="carpeta del proyecto (por defecto, la actual)")
    parser.add_argument("--profundidad", type=int, metavar="N",
                        help="cuántos saltos seguir (1 = solo lo directo; por defecto, todos)")
    args = parser.parse_args(argv)
    if args.profundidad is not None and args.profundidad < 1:
        parser.error("--profundidad debe ser 1 o más")
    try:
        _show(args.proyecto.resolve(), args.archivo, args.profundidad)
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"Error: {exc}")
    except KeyboardInterrupt:
        sys.exit("Cancelado.")


def gather(root: Path, file: Path, depth: int | None = None) -> Report:
    """Reúne los datos sin usar el modelo ni imprimir; `root`, ya resuelta."""
    if not root.is_dir():
        raise ValueError(f"No es una carpeta: {root}")
    path = resolve_file(root, file)
    suffix = path.suffix.lower()
    if suffix != ".py" and suffix not in SCRIPT_EXTENSIONS:
        raise ValueError("solo se siguen las dependencias de archivos .py, .ts, .tsx, .js y .jsx.")
    name = path.relative_to(root).as_posix()
    notices: list[str] = []
    if suffix == ".py":
        graph = DependencyGraph(read_files(root, notices, {".py"}, path), root.name)
    else:
        files = read_files(root, notices, {*SCRIPT_EXTENSIONS, *CONFIG_EXTENSIONS}, path)
        graph = TypeScriptGraph(files, root)
    direct = graph.imports(name)
    dependencies, dependents = graph.dependencies(name, depth), graph.dependents(name, depth)
    partial = ((" ", "de él solo se siguen los import de una línea.") if suffix == ".py"
               else (" entero ", "sus dependencias pueden estar incompletas."))
    notices += [f"{p} no se puede analizar{partial[0]}(errores de sintaxis o código demasiado "
                f"anidado): {partial[1]}"
                for p in sorted(graph.broken)]
    notices += [f"{p} tiene import dudosos ({', '.join(names)}): puede depender de más archivos."
                for p, names in sorted(graph.ambiguous.items()) if p != name]
    return Report(name, dependencies, dependents, direct, notices)


def _show(root: Path, file: Path, depth: int | None) -> None:
    report = gather(root, file, depth)
    direct = report.direct
    print(report.file)
    _print_levels("Depende de", report.dependencies)
    _print_levels("Dependen de él", report.dependents)
    for title, names in (("Fuera del proyecto o no encontradas (no se leen)", direct.external),
                         ("Sin resolver", direct.unresolved),
                         ("Dudosas, pueden ser más de una cosa (no se siguen)", direct.ambiguous),
                         ("Del proyecto, pero no se leen", direct.unread)):
        if names:
            print(f"{title}: {', '.join(names)}")
    for notice in report.notices:
        print(f"Aviso: {notice}", file=sys.stderr)


def _print_levels(title: str, files: list[tuple[str, int]]) -> None:
    print(f"{title}:" if files else f"{title}: ningún archivo del proyecto")
    for path, level in files:
        print(f"  {path}" + ("" if level == 1 else f"  (indirecto, a {level} saltos)"))


if __name__ == "__main__":
    main()
