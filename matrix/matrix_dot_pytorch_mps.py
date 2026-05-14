from __future__ import annotations

from time import perf_counter

from matrix_dot_lib import generate_matrices, parse_args, print_result, validate_params

try:
    import torch
except ImportError as exc:
    raise SystemExit("Este script requiere pytorch. Instala con: pip install torch") from exc


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN con PyTorch (MPS)")
    validate_params(args.workers, args.complexity)

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS no esta disponible en este entorno/dispositivo")

    matrix_a, matrix_b = generate_matrices(args.complexity)
    device = torch.device("mps")

    a = torch.tensor(matrix_a, dtype=torch.int64, device=device)
    b = torch.tensor(matrix_b, dtype=torch.int64, device=device)

    start = perf_counter()
    output = torch.matmul(a, b)
    if hasattr(torch, "mps"):
        torch.mps.synchronize()
    elapsed = perf_counter() - start

    print_result("pytorch.matmul(mps)", args.workers, args.complexity, elapsed, int(output.sum().item()))


if __name__ == "__main__":
    main()
