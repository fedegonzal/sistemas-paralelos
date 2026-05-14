from __future__ import annotations

import multiprocessing as mp
from time import perf_counter

from matrix_dot_lib import (
    matrix_checksum,
    multiply_matrices,
    parse_args,
    print_result,
    split_ranges,
    validate_params,
    generate_matrices,
)

_GLOBAL_A: list[list[int]] | None = None
_GLOBAL_B: list[list[int]] | None = None


def _init_pool(matrix_a: list[list[int]], matrix_b: list[list[int]]) -> None:
    global _GLOBAL_A, _GLOBAL_B
    _GLOBAL_A = matrix_a
    _GLOBAL_B = matrix_b


def _compute_chunk(row_range: tuple[int, int]) -> tuple[int, list[list[int]]]:
    start_row, end_row = row_range
    if _GLOBAL_A is None or _GLOBAL_B is None:
        raise RuntimeError("Matrices no inicializadas en worker")

    rows = multiply_matrices(_GLOBAL_A, _GLOBAL_B, start_row, end_row)
    return start_row, rows


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN en paralelo con multiprocessing.Pool")
    validate_params(args.workers, args.complexity)

    matrix_a, matrix_b = generate_matrices(args.complexity)
    ranges = split_ranges(args.complexity, args.workers)
    result: list[list[int]] = [[0] * args.complexity for _ in range(args.complexity)]

    start = perf_counter()
    with mp.Pool(processes=args.workers, initializer=_init_pool, initargs=(matrix_a, matrix_b)) as pool:
        for start_row, rows in pool.map(_compute_chunk, ranges):
            for offset, row in enumerate(rows):
                result[start_row + offset] = row
    elapsed = perf_counter() - start

    print_result(
        "multiprocessing.Pool",
        args.workers,
        args.complexity,
        elapsed,
        matrix_checksum(result),
    )


if __name__ == "__main__":
    main()
