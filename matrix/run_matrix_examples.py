from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "matrix_dot_secuential.py",
    "matrix_dot_threading.py",
    "matrix_dot_multiprocessing.py",
    "matrix_dot_numba_serial.py",
    "matrix_dot_numba.py",
    "matrix_dot_numpy.py",
    "matrix_dot_pytorch_cpu.py",
    "matrix_dot_pytorch_mps.py",
    "matrix_dot_pytorch_cuda.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta todos los ejemplos de matrix dot con los mismos parametros"
    )
    parser.add_argument("--workers", type=int, default=4, help="Cantidad de workers")
    parser.add_argument("--complexity", type=int, default=256, help="Tamano N para matrices NxN")
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Detiene la ejecucion si algun script falla",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    failures: list[str] = []

    for script_name in SCRIPTS:
        script_path = base_dir / script_name
        command = [
            sys.executable,
            str(script_path),
            "--workers",
            str(args.workers),
            "--complexity",
            str(args.complexity),
        ]

        print(f"\n{'=' * 72}")
        print(f"Ejecutando: {script_name}")
        print("Comando:", " ".join(command))
        print(f"{'=' * 72}")

        completed = subprocess.run(command, check=False)

        if completed.returncode != 0:
            failures.append(script_name)
            print(f"Fallo: {script_name} (exit code {completed.returncode})")
            if args.stop_on_error:
                return completed.returncode

    print(f"\n{'=' * 72}")
    if failures:
        print("Finalizado con errores en:")
        for script_name in failures:
            print(f"- {script_name}")
        return 1

    print("Finalizado correctamente. Todos los scripts se ejecutaron bien.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
