from __future__ import annotations

from time import perf_counter

from matrix_dot_lib import (
    multiply_matrices_numba,
    parse_args,
    print_result,
    validate_params,
    generate_matrices,
)

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Este script requiere numpy. Instala con: pip install numpy"
    ) from exc

try:
    from numba import set_num_threads
except ImportError as exc:
    raise SystemExit(
        "Este script requiere numba. Instala con: pip install numba"
    ) from exc


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN con numba")
    validate_params(args.workers, args.complexity)

    matrix_a, matrix_b = generate_matrices(args.complexity)
    a = np.array(matrix_a, dtype=np.int64)
    b = np.array(matrix_b, dtype=np.int64)

    dot_numba = multiply_matrices_numba(parallel=True)
    set_num_threads(args.workers)

    # Warm-up JIT: compila con una matriz 1x1 (mismo dtype) para no contar
    # compilacion en la medicion; el tiempo medido usa la matriz completa.
    dot_numba(a[:1, :1], b[:1, :1])
    start = perf_counter()
    output = dot_numba(a, b)
    elapsed = perf_counter() - start

    print_result("numba.njit(parallel=True)", args.workers, args.complexity, elapsed, int(output.sum()))


if __name__ == "__main__":
    main()
