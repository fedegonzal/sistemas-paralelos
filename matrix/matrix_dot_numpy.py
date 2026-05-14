from __future__ import annotations

from time import perf_counter

from matrix_dot_lib import (
    multiply_matrices_numpy,
    parse_args,
    print_result,
    validate_params,
    generate_matrices,
)


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN con numpy")
    validate_params(args.workers, args.complexity)

    matrix_a, matrix_b = generate_matrices(args.complexity)
    start = perf_counter()
    try:
        output = multiply_matrices_numpy(matrix_a, matrix_b)
    except RuntimeError as exc:
        raise SystemExit("Este script requiere numpy. Instala con: pip install numpy") from exc
    elapsed = perf_counter() - start

    # En numpy, --workers se mantiene por consistencia de interfaz.
    print_result("numpy.matmul", args.workers, args.complexity, elapsed, int(output.sum()))


if __name__ == "__main__":
    main()
