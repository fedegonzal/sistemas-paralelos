from __future__ import annotations

from time import perf_counter

import numpy as np

from sobel_lib import (
    image_checksum,
    load_grayscale_image,
    parse_args,
    print_result,
    save_output_image,
    validate_params,
)

try:
    from numba import njit, prange, set_num_threads
except ImportError as exc:
    raise SystemExit("Este script requiere numba. Instala con: pip install numba") from exc


@njit(parallel=True)
def sobel_numba_parallel(gray_image: np.ndarray) -> np.ndarray:
    height, width = gray_image.shape
    result = np.zeros((height, width), dtype=np.uint8)

    if height < 3 or width < 3:
        return result

    source = gray_image.astype(np.int32)

    for row in prange(1, height - 1):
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

            magnitude = int((gx * gx + gy * gy) ** 0.5)
            result[row, col] = 255 if magnitude > 255 else magnitude

    return result


def main() -> None:
    args = parse_args("Filtro Sobel con numba")

    try:
        validate_params(args.image_path, args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    gray_image = load_grayscale_image(args.image_path)
    set_num_threads(args.workers)

    # Warm-up JIT para no contar compilacion en la medicion principal.
    sobel_numba_parallel(gray_image[:3, :3])

    start = perf_counter()
    result = sobel_numba_parallel(gray_image)
    elapsed = perf_counter() - start

    output_path = save_output_image(result, args.image_path, "numba")
    print_result(
        "numba.njit(parallel=True)",
        args.workers,
        args.image_path,
        gray_image.shape,
        elapsed,
        image_checksum(result),
        output_path,
    )


if __name__ == "__main__":
    main()
