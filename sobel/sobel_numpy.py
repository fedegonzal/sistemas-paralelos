from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtro Sobel con NumPy")
    parser.add_argument("--input", required=True, help="Ruta de la imagen de entrada")
    parser.add_argument("--output", default="sobel_numpy_output.png", help="Ruta de la imagen de salida")
    return parser.parse_args()


def white_percentage(gray: np.ndarray) -> float:
    total_pixels = gray.size
    white_pixels = np.count_nonzero(gray == 255)
    return float(white_pixels) * 100.0 / float(total_pixels)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"No existe la imagen de entrada: {input_path}")

    image = Image.open(input_path).convert("RGB")
    width, height = image.size

    start_gray = perf_counter()
    rgb = np.asarray(image, dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    elapsed_gray = perf_counter() - start_gray

    start_sobel = perf_counter()
    gray_f = gray_u8.astype(np.float32)
    sobel = np.zeros_like(gray_u8, dtype=np.uint8)

    gx = (
        -1 * gray_f[:-2, :-2]
        + 1 * gray_f[:-2, 2:]
        - 2 * gray_f[1:-1, :-2]
        + 2 * gray_f[1:-1, 2:]
        - 1 * gray_f[2:, :-2]
        + 1 * gray_f[2:, 2:]
    )

    gy = (
        1 * gray_f[:-2, :-2]
        + 2 * gray_f[:-2, 1:-1]
        + 1 * gray_f[:-2, 2:]
        - 1 * gray_f[2:, :-2]
        - 2 * gray_f[2:, 1:-1]
        - 1 * gray_f[2:, 2:]
    )

    mag = np.hypot(gx, gy)
    sobel[1:-1, 1:-1] = np.clip(mag, 0, 255).astype(np.uint8)
    elapsed_sobel = perf_counter() - start_sobel

    Image.fromarray(sobel, mode="L").save(output_path)

    total = elapsed_gray + elapsed_sobel
    white_pct = white_percentage(sobel)

    print("Modo: sobel_numpy")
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
