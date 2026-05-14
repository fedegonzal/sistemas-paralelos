from __future__ import annotations

import threading
from queue import Queue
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


def _worker(
    task_queue: Queue[tuple[int, int] | None],
    gray_image: np.ndarray,
    result: np.ndarray,
) -> None:
    while True:
        task = task_queue.get()
        if task is None:
            task_queue.task_done()
            break

        start_row, end_row = task
        result[start_row:end_row, :] = sobel_rows(gray_image, start_row, end_row)
        task_queue.task_done()


def main() -> None:
    args = parse_args("Filtro Sobel en paralelo con threading")

    try:
        validate_params(args.image_path, args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    gray_image = load_grayscale_image(args.image_path)
    height, width = gray_image.shape
    result = np.zeros((height, width), dtype=np.uint8)

    ranges = split_interior_ranges(height, args.workers)
    task_queue: Queue[tuple[int, int] | None] = Queue()

    threads: list[threading.Thread] = []
    for _ in range(min(args.workers, max(1, len(ranges)))):
        thread = threading.Thread(target=_worker, args=(task_queue, gray_image, result))
        thread.start()
        threads.append(thread)

    start = perf_counter()

    for row_range in ranges:
        task_queue.put(row_range)

    for _ in threads:
        task_queue.put(None)

    task_queue.join()

    for thread in threads:
        thread.join()

    elapsed = perf_counter() - start

    output_path = save_output_image(result, args.image_path, "threading")
    print_result(
        "threading",
        args.workers,
        args.image_path,
        gray_image.shape,
        elapsed,
        image_checksum(result),
        output_path,
    )


if __name__ == "__main__":
    main()
