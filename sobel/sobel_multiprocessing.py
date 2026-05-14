from __future__ import annotations

import multiprocessing as mp
from time import perf_counter

import numpy as np

from sobel_lib import (
    image_checksum,
    load_grayscale_image,
    parse_args,
    print_result,
    save_output_image,
    sobel_rows,
    split_interior_ranges,
    validate_params,
)

_GLOBAL_IMAGE: np.ndarray | None = None


def _init_pool(gray_image: np.ndarray) -> None:
    global _GLOBAL_IMAGE
    _GLOBAL_IMAGE = gray_image


def _compute_chunk(row_range: tuple[int, int]) -> tuple[int, np.ndarray]:
    if _GLOBAL_IMAGE is None:
        raise RuntimeError("Imagen no inicializada en worker")

    start_row, end_row = row_range
    return start_row, sobel_rows(_GLOBAL_IMAGE, start_row, end_row)


def main() -> None:
    args = parse_args("Filtro Sobel en paralelo con multiprocessing.Pool")

    try:
        validate_params(args.image_path, args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    gray_image = load_grayscale_image(args.image_path)
    height, width = gray_image.shape
    ranges = split_interior_ranges(height, args.workers)
    result = np.zeros((height, width), dtype=np.uint8)

    start = perf_counter()

    if ranges:
        with mp.Pool(processes=min(args.workers, len(ranges)), initializer=_init_pool, initargs=(gray_image,)) as pool:
            for start_row, chunk in pool.map(_compute_chunk, ranges):
                end_row = start_row + chunk.shape[0]
                result[start_row:end_row, :] = chunk

    elapsed = perf_counter() - start

    output_path = save_output_image(result, args.image_path, "multiprocessing")
    print_result(
        "multiprocessing.Pool",
        args.workers,
        args.image_path,
        gray_image.shape,
        elapsed,
        image_checksum(result),
        output_path,
    )


if __name__ == "__main__":
    main()
