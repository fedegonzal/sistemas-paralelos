from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

try:
    from numba import njit, prange
except ImportError as exc:
    raise RuntimeError("Numba no esta disponible en este entorno") from exc


@njit(parallel=True)
def rgb_to_gray_numba(rgb: np.ndarray) -> np.ndarray:
    height, width, _ = rgb.shape
    gray = np.empty((height, width), dtype=np.uint8)

    for y in prange(height):
        for x in range(width):
            r = float(rgb[y, x, 0])
            g = float(rgb[y, x, 1])
            b = float(rgb[y, x, 2])
            i = int(0.299 * r + 0.587 * g + 0.114 * b)

            if i < 0:
                i = 0
            elif i > 255:
                i = 255

            gray[y, x] = i

    return gray


@njit(parallel=True)
def sobel_numba_parallel(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    out = np.zeros((height, width), dtype=np.uint8)

    for y in prange(1, height - 1):
        for x in range(1, width - 1):
            a00 = np.int32(gray[y - 1, x - 1])
            a01 = np.int32(gray[y - 1, x])
            a02 = np.int32(gray[y - 1, x + 1])
            a10 = np.int32(gray[y, x - 1])
            a12 = np.int32(gray[y, x + 1])
            a20 = np.int32(gray[y + 1, x - 1])
            a21 = np.int32(gray[y + 1, x])
            a22 = np.int32(gray[y + 1, x + 1])

            gx = (
                -a00
                + a02
                - 2 * a10
                + 2 * a12
                - a20
                + a22
            )

            gy = (
                a00
                + 2 * a01
                + a02
                - a20
                - 2 * a21
                - a22
            )

            mag = int(math.sqrt(gx * gx + gy * gy))
            if mag > 255:
                mag = 255
            out[y, x] = mag

    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtro Sobel con Numba paralelo")
    parser.add_argument("--input", required=True, help="Ruta de la imagen de entrada")
    parser.add_argument("--output", default="sobel_numba_parallel_output.png", help="Ruta de la imagen de salida")
    return parser.parse_args()


def white_percentage(gray: np.ndarray) -> float:
    total_pixels = gray.size
    white_pixels = np.count_nonzero(gray == 255)
    return float(white_pixels) * 100.0 / float(total_pixels)


def warmup_jit() -> None:
    rgb_dummy = np.zeros((4, 4, 3), dtype=np.uint8)
    gray_dummy = np.zeros((4, 4), dtype=np.uint8)
    rgb_to_gray_numba(rgb_dummy)
    sobel_numba_parallel(gray_dummy)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"No existe la imagen de entrada: {input_path}")

    image = Image.open(input_path).convert("RGB")
    width, height = image.size
    rgb = np.asarray(image, dtype=np.uint8)

    warmup_jit()

    start_gray = perf_counter()
    gray = rgb_to_gray_numba(rgb)
    elapsed_gray = perf_counter() - start_gray

    start_sobel = perf_counter()
    sobel = sobel_numba_parallel(gray)
    elapsed_sobel = perf_counter() - start_sobel

    Image.fromarray(sobel, mode="L").save(output_path)

    total = elapsed_gray + elapsed_sobel
    white_pct = white_percentage(sobel)

    print("Modo: sobel_numba_parallel")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Ancho: {width}")
    print(f"Alto: {height}")
    print(f"Porcentaje de blancos (%): {white_pct:.6f}")
    print(f"Tiempo RGB->gris (segundos): {elapsed_gray:.6f}")
    print(f"Tiempo Sobel (segundos): {elapsed_sobel:.6f}")
    print(f"Tiempo total (segundos): {total:.6f}")


if __name__ == "__main__":
    main()
