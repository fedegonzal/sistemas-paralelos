from __future__ import annotations

import argparse
import random
from typing import Iterable

DEFAULT_COMPLEXITY = 256
DEFAULT_WORKERS = 4
DEFAULT_SEED = 2026


def parse_args(description: str, default_workers: int = DEFAULT_WORKERS) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workers", type=int, default=default_workers, help="Cantidad de workers")
    parser.add_argument("--complexity", type=int, default=DEFAULT_COMPLEXITY, help="Tamano N para matrices NxN")
    return parser.parse_args()


def validate_params(workers: int, complexity: int) -> None:
    if workers < 1:
        raise ValueError("--workers debe ser mayor o igual a 1")
    if complexity < 1:
        raise ValueError("--complexity debe ser mayor o igual a 1")


def generate_matrices(complexity: int, seed: int = DEFAULT_SEED) -> tuple[list[list[int]], list[list[int]]]:
    rng = random.Random(seed)
    matrix_a = [[rng.randint(0, 99) for _ in range(complexity)] for _ in range(complexity)]
    matrix_b = [[rng.randint(0, 99) for _ in range(complexity)] for _ in range(complexity)]
    return matrix_a, matrix_b


def multiply_matrices(
    matrix_a: list[list[int]],
    matrix_b: list[list[int]],
    start_row: int = 0,
    end_row: int | None = None,
) -> list[list[int]]:
    if end_row is None:
        end_row = len(matrix_a)

    result_rows: list[list[int]] = []

    for row_idx in range(start_row, end_row):
        row_a = matrix_a[row_idx]
        size = len(row_a)
        row_result: list[int] = []

        for col_idx in range(size):
            acc = 0
            for k in range(size):
                acc += row_a[k] * matrix_b[k][col_idx]
            row_result.append(acc)

        result_rows.append(row_result)

    return result_rows


def multiply_matrices_transposed(
    matrix_a: list[list[int]],
    matrix_b: list[list[int]],
    start_row: int = 0,
    end_row: int | None = None,
) -> list[list[int]]:
    if end_row is None:
        end_row = len(matrix_a)

    matrix_bt = [list(col) for col in zip(*matrix_b)]
    result_rows: list[list[int]] = []

    for row_idx in range(start_row, end_row):
        row_a = matrix_a[row_idx]
        row_result: list[int] = []

        for row_bt in matrix_bt:
            row_result.append(sum(a * b for a, b in zip(row_a, row_bt)))

        result_rows.append(row_result)

    return result_rows


def multiply_matrices_numpy(matrix_a: list[list[int]], matrix_b: list[list[int]]):
    """Multiplicacion de matrices usando numpy.matmul."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Numpy no esta disponible") from exc

    a = np.array(matrix_a, dtype=np.int64)
    b = np.array(matrix_b, dtype=np.int64)
    return np.matmul(a, b)


def multiply_matrices_numba(parallel: bool = True):
    """Crea y devuelve la version JIT de multiplicacion de matrices con numba."""
    try:
        import numpy as np
        from numba import njit, prange
    except ImportError as exc:
        raise RuntimeError("Numba no esta disponible") from exc

    @njit(parallel=False)
    def dot_numba_serial(a, b):
        size = a.shape[0]
        out = np.zeros((size, size), dtype=np.int64)

        for i in range(size):
            for j in range(size):
                acc = 0
                for k in range(size):
                    acc += a[i, k] * b[k, j]
                out[i, j] = acc

        return out

    @njit(parallel=True)
    def dot_numba_parallel(a, b):
        size = a.shape[0]
        out = np.zeros((size, size), dtype=np.int64)

        for i in prange(size):
            for j in range(size):
                acc = 0
                for k in range(size):
                    acc += a[i, k] * b[k, j]
                out[i, j] = acc

        return out

    if parallel:
        return dot_numba_parallel

    return dot_numba_serial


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


def matrix_checksum(matrix: Iterable[Iterable[int]]) -> int:
    return sum(sum(row) for row in matrix)


def print_result(mode: str, workers: int, complexity: int, elapsed: float, checksum: int) -> None:
    print(f"Modo: {mode}")
    print(f"Workers: {workers}")
    print(f"Complexity (N): {complexity}")
    print(f"Seed: {DEFAULT_SEED}")
    print(f"Checksum: {checksum}")
    print(f"Tiempo (segundos): {elapsed:.6f}")
