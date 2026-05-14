from __future__ import annotations

from time import perf_counter

from matrix_dot_lib import (
    matrix_checksum,
    multiply_matrices_transposed,
    parse_args,
    print_result,
    validate_params,
    generate_matrices,
)


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN transpuesta en forma secuencial", default_workers=1)
    validate_params(args.workers, args.complexity)

    matrix_a, matrix_b = generate_matrices(args.complexity)
    start = perf_counter()
    result = multiply_matrices_transposed(matrix_a, matrix_b)
    elapsed = perf_counter() - start

    print_result("secuential(transposed)", args.workers, args.complexity, elapsed, matrix_checksum(result))


if __name__ == "__main__":
    main()
