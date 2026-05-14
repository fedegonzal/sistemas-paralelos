from __future__ import annotations

from time import perf_counter

from sobel_lib import (
    image_checksum,
    load_grayscale_image,
    parse_args,
    print_result,
    save_output_image,
    sobel_secuential,
    validate_params,
)


def main() -> None:
    args = parse_args("Filtro Sobel en forma secuencial", default_workers=1)

    try:
        validate_params(args.image_path, args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    image = load_grayscale_image(args.image_path)

    start = perf_counter()
    edge_image = sobel_secuential(image)
    elapsed = perf_counter() - start

    output_path = save_output_image(edge_image, args.image_path, "secuential")
    print_result(
        "secuential",
        args.workers,
        args.image_path,
        image.shape,
        elapsed,
        image_checksum(edge_image),
        output_path,
    )


if __name__ == "__main__":
    main()
