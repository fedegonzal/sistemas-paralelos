from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_WORKERS = 4


def parse_args(description: str, default_workers: int = DEFAULT_WORKERS) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", dest="image_path", required=True, type=Path, help="Ruta de la imagen de entrada")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help="Cantidad de workers",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Bandera de compatibilidad para mantener una interfaz comun",
    )
    return parser.parse_args()


def validate_params(image_path: Path, workers: int) -> None:
    if workers < 1:
        raise ValueError("workers debe ser mayor o igual a 1")
    if not image_path.exists():
        raise ValueError(f"La imagen no existe: {image_path}")
    if not image_path.is_file():
        raise ValueError(f"La ruta no es un archivo: {image_path}")


def load_grayscale_image(image_path: Path) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow no esta disponible") from exc

    with Image.open(image_path) as img:
        gray = img.convert("L")
        return np.array(gray, dtype=np.uint8)


def save_output_image(edge_image: np.ndarray, image_path: Path, mode: str) -> Path:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow no esta disponible") from exc

    output_path = image_path.with_name(f"{image_path.stem}_sobel_{mode}.png")
    Image.fromarray(edge_image, mode="L").save(output_path)
    return output_path


def split_ranges(total_rows: int, workers: int) -> list[tuple[int, int]]:
    workers = min(workers, total_rows)
    base = total_rows // workers
    rem = total_rows % workers

    ranges: list[tuple[int, int]] = []
    start = 0
    for worker_idx in range(workers):
        step = base + (1 if worker_idx < rem else 0)
        end = start + step
        ranges.append((start, end))
        start = end

    return ranges


def split_interior_ranges(height: int, workers: int) -> list[tuple[int, int]]:
    interior_rows = max(0, height - 2)
    if interior_rows == 0:
        return []

    return [(start + 1, end + 1) for start, end in split_ranges(interior_rows, workers)]


def sobel_rows(gray_image: np.ndarray, start_row: int, end_row: int) -> np.ndarray:
    height, width = gray_image.shape
    out = np.zeros((max(0, end_row - start_row), width), dtype=np.uint8)

    if height < 3 or width < 3:
        return out

    source = gray_image.astype(np.int32, copy=False)

    for row in range(start_row, end_row):
        if row <= 0 or row >= height - 1:
            continue

        row_out = out[row - start_row]

        for col in range(1, width - 1):
            gx = (
                -source[row - 1, col - 1]
                + source[row - 1, col + 1]
                - 2 * source[row, col - 1]
                + 2 * source[row, col + 1]
                - source[row + 1, col - 1]
                + source[row + 1, col + 1]
            )
            gy = (
                source[row - 1, col - 1]
                + 2 * source[row - 1, col]
                + source[row - 1, col + 1]
                - source[row + 1, col - 1]
                - 2 * source[row + 1, col]
                - source[row + 1, col + 1]
            )

            magnitude = int(np.hypot(gx, gy))
            row_out[col] = 255 if magnitude > 255 else magnitude

    return out


def sobel_secuential(gray_image: np.ndarray) -> np.ndarray:
    height, width = gray_image.shape
    result = np.zeros((height, width), dtype=np.uint8)

    if height < 3 or width < 3:
        return result

    result[1 : height - 1, :] = sobel_rows(gray_image, 1, height - 1)
    return result


def sobel_numpy(gray_image: np.ndarray) -> np.ndarray:
    height, width = gray_image.shape
    result = np.zeros((height, width), dtype=np.uint8)

    if height < 3 or width < 3:
        return result

    source = gray_image.astype(np.int32, copy=False)

    gx = (
        -source[:-2, :-2]
        + source[:-2, 2:]
        - 2 * source[1:-1, :-2]
        + 2 * source[1:-1, 2:]
        - source[2:, :-2]
        + source[2:, 2:]
    )
    gy = (
        source[:-2, :-2]
        + 2 * source[:-2, 1:-1]
        + source[:-2, 2:]
        - source[2:, :-2]
        - 2 * source[2:, 1:-1]
        - source[2:, 2:]
    )

    magnitude = np.hypot(gx, gy)
    result[1:-1, 1:-1] = np.clip(magnitude, 0, 255).astype(np.uint8)
    return result


def image_checksum(image: np.ndarray) -> int:
    return int(image.sum(dtype=np.uint64))


def print_result(
    mode: str,
    workers: int,
    image_path: Path,
    shape: tuple[int, int],
    elapsed: float,
    checksum: int,
    output_path: Path,
) -> None:
    print(f"Modo: {mode}")
    print(f"Workers: {workers}")
    print(f"Imagen: {image_path}")
    print(f"Resolucion: {shape[1]}x{shape[0]}")
    print(f"Checksum: {checksum}")
    print(f"Tiempo (segundos): {elapsed:.6f}")
    print(f"Salida: {output_path}")
