from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "sobel_secuential.py",
    "sobel_threading.py",
    "sobel_multiprocessing.py",
    "sobel_numpy.py",
    "sobel_numba_serial.py",
    "sobel_numba.py",
    "sobel_pytorch_cpu.py",
    "sobel_pytorch_mps.py",
    "sobel_pytorch_cuda.py",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta todos los ejemplos de Sobel con la misma imagen y cantidad de workers"
    )
    parser.add_argument("--image", dest="image_path", required=True, type=Path, help="Ruta de la imagen de entrada")
    parser.add_argument("--workers", type=int, default=4, help="Cantidad de workers")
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
            "--image",
            str(args.image_path),
            "--workers",
            str(args.workers),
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
