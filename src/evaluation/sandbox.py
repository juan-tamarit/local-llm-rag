"""Ejecuta las pruebas de un código generado en un proceso aparte y acotado.

No es una jaula: el código conserva los permisos de quien lanza la medición, así que puede
leer y escribir fuera de la carpeta temporal y usar la red. Solo se limita el tiempo, la
memoria (en Windows), la salida guardada, los procesos que deja vivos (en Linux y macOS, no
los que abran su propia sesión) y las variables de entorno que recibe.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Thread

TIMEOUT = 10                  # segundos
MAX_OUTPUT = 4000             # bytes de salida que se conservan (los últimos)
MAX_MEMORY = 1024 ** 3        # bytes entre todos los procesos

# Espera una línea antes de ejecutar nada: da tiempo a meter el proceso en su grupo,
# de modo que todo lo que lance quede dentro.
# Esa línea es la marca de éxito: llega por la entrada estándar para que el código probado no
# pueda leerla de ningún archivo, y solo se imprime si las pruebas terminan.
_BOOT = ("marca = input(); import runpy; "
         "runpy.run_path('prueba.py', run_name='__main__'); print(marca)")


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    detail: str = ""          # por qué ha fallado


def run_checks(files: dict[str, str], test: str, timeout: float = TIMEOUT) -> CheckResult:
    """Escribe `files` en una carpeta temporal y ejecuta allí el código de `test`."""
    # El código podría salir con éxito antes de llegar a las comprobaciones: solo vale esta marca.
    passed = f"PRUEBAS-SUPERADAS-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, content in {**files, "prueba.py": test}.items():
            Path(folder, name).write_text(content, encoding="utf-8")
        code, output = _run(folder, passed, timeout)
    if code is None:
        return CheckResult(False, f"superó el límite de {timeout:g} s")
    if code == 0 and passed in output:
        return CheckResult(True)
    return CheckResult(False, output.strip()[-600:] or f"terminó con código {code}")


def _run(folder: str, marker: str, timeout: float) -> tuple[int | None, str]:
    """(código de salida, o None si se agotó el tiempo; final de la salida)."""
    env = {"TEMP": folder, "TMP": folder, "TMPDIR": folder}
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]
        # En su propio grupo, para que el Ctrl+C que interrumpe la medición no le llegue.
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    # El intérprete base: el de .venv en Windows lanza otro proceso, que escaparía del grupo.
    process = subprocess.Popen(
        [sys._base_executable, "-E", "-S", "-X", "utf8", "-c", _BOOT], cwd=folder, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)
    kill_tree = None
    tail = bytearray()

    def drain() -> None:
        while chunk := process.stdout.read1(65536):
            tail.extend(chunk)
            del tail[:-MAX_OUTPUT]

    reader = Thread(target=drain, daemon=True)
    try:
        kill_tree = _group(process)
        reader.start()
        process.stdin.write(f"{marker}\n".encode())
        process.stdin.close()
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            code = None
    finally:
        if kill_tree:
            kill_tree()       # también lo que haya dejado vivo al terminar bien
        process.kill()
        process.wait()
        if reader.ident:
            reader.join(5)
    return code, tail.decode("utf-8", errors="replace")


def _group(process: subprocess.Popen):
    """Agrupa el proceso y sus descendientes; devuelve la función que los mata a todos."""
    if os.name != "nt":
        def kill_group() -> None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return kill_group

    # En Windows matar a un proceso no mata a sus hijos: hace falta un "Job Object".
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimits),
                    ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    job = kernel.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000 | 0x200    # matar al cerrar | memoria
    limits.JobMemoryLimit = MAX_MEMORY
    if not (job and kernel.SetInformationJobObject(
                job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, int(process._handle))):
        error = ctypes.WinError(ctypes.get_last_error())
        if job:
            kernel.CloseHandle(job)
        raise error
    return lambda: kernel.CloseHandle(job)
