from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filtro Sobel secuencial")
    parser.add_argument("--input", required=True, help="Ruta de la imagen de entrada")
    parser.add_argument("--output", default="sobel_secuencial_output.png", help="Ruta de la imagen de salida")
    return parser.parse_args()


def load_rgb_pixels(image_path: Path) -> tuple[list[list[tuple[int, int, int]]], int, int]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    pixels = list(image.getdata())

    matrix: list[list[tuple[int, int, int]]] = []
    for y in range(height):
        row_start = y * width
        row_end = row_start + width
        matrix.append(pixels[row_start:row_end])

    return matrix, width, height


def rgb_to_gray_secuencial(rgb: list[list[tuple[int, int, int]]]) -> list[list[int]]:
    gray: list[list[int]] = []

    for row in rgb:
        gray_row: list[int] = []
        for r, g, b in row:
            i = int(0.299 * r + 0.587 * g + 0.114 * b)
            if i < 0:
                i = 0
            elif i > 255:
                i = 255
            gray_row.append(i)
        gray.append(gray_row)

    return gray


def sobel_secuencial(gray: list[list[int]]) -> list[list[int]]:
    height = len(gray)
    width = len(gray[0])

    gx_kernel = (
        (-1, 0, 1),
        (-2, 0, 2),
        (-1, 0, 1),
    )
    gy_kernel = (
        (1, 2, 1),
        (0, 0, 0),
        (-1, -2, -1),
    )

    out = [[0 for _ in range(width)] for _ in range(height)]

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            gx = 0
            gy = 0

            for ky in range(3):
                for kx in range(3):
                    p = gray[y + ky - 1][x + kx - 1]
                    gx += p * gx_kernel[ky][kx]
                    gy += p * gy_kernel[ky][kx]

            mag = int(math.sqrt(gx * gx + gy * gy))
            out[y][x] = 255 if mag > 255 else mag

    return out


def save_grayscale_pixels(gray: list[list[int]], output_path: Path) -> None:
    height = len(gray)
    width = len(gray[0])

    flat: list[int] = []
    for row in gray:
        flat.extend(row)

    out_img = Image.new("L", (width, height))
    out_img.putdata(flat)
    out_img.save(output_path)


def white_percentage(gray: list[list[int]]) -> float:
    total_pixels = len(gray) * len(gray[0])
    white_pixels = 0

    for row in gray:
        for value in row:
            if value == 255:
                white_pixels += 1

    return (white_pixels / total_pixels) * 100.0


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"No existe la imagen de entrada: {input_path}")

    rgb, width, height = load_rgb_pixels(input_path)

    start_gray = perf_counter()
    gray = rgb_to_gray_secuencial(rgb)
    elapsed_gray = perf_counter() - start_gray

    start_sobel = perf_counter()
    sobel = sobel_secuencial(gray)
    elapsed_sobel = perf_counter() - start_sobel

    save_grayscale_pixels(sobel, output_path)
    white_pct = white_percentage(sobel)
    total = elapsed_gray + elapsed_sobel

    print("Modo: sobel_secuencial")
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
