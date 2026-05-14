from __future__ import annotations

import threading
from queue import Queue
from time import perf_counter

from matrix_dot_lib import (
    matrix_checksum,
    multiply_matrices,
    parse_args,
    print_result,
    validate_params,
    generate_matrices,
)


def _worker(
    task_queue: Queue[tuple[int, list[int]] | None],
    matrix_b: list[list[int]],
    result: list[list[int]],
) -> None:
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break

        row_idx, row_a = task
        result[row_idx] = multiply_matrices([row_a], matrix_b)[0]
        task_queue.task_done()


def main() -> None:
    args = parse_args("Multiplicacion de matrices NxN en paralelo con threading")
    validate_params(args.workers, args.complexity)

    matrix_a, matrix_b = generate_matrices(args.complexity)
    size = args.complexity

    task_queue: Queue[tuple[int, list[int]] | None] = Queue()
    result: list[list[int]] = [[0] * size for _ in range(size)]

    threads: list[threading.Thread] = []
    for _ in range(args.workers):
        thread = threading.Thread(target=_worker, args=(task_queue, matrix_b, result))
        thread.start()
        threads.append(thread)

    start = perf_counter()
    for row_idx, row_a in enumerate(matrix_a):
        task_queue.put((row_idx, row_a))

    for _ in threads:
        task_queue.put(None)

    task_queue.join()

    for thread in threads:
        thread.join()
    elapsed = perf_counter() - start

    print_result("threading", args.workers, args.complexity, elapsed, matrix_checksum(result))


if __name__ == "__main__":
    main()
