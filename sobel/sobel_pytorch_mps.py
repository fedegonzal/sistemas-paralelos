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
    import torch
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit("Este script requiere pytorch. Instala con: pip install torch") from exc


def sobel_torch(gray_image: np.ndarray, device: torch.device) -> np.ndarray:
    height, width = gray_image.shape
    result = np.zeros((height, width), dtype=np.uint8)

    if height < 3 or width < 3:
        return result

    img = torch.tensor(gray_image, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    kernel_x = torch.tensor(
        [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    kernel_y = torch.tensor(
        [[[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    gx = F.conv2d(img, kernel_x, padding=0)
    gy = F.conv2d(img, kernel_y, padding=0)

    magnitude = torch.sqrt(gx * gx + gy * gy).clamp(0.0, 255.0).to(torch.uint8)
    result[1:-1, 1:-1] = magnitude.squeeze(0).squeeze(0).cpu().numpy()
    return result


def main() -> None:
    args = parse_args("Filtro Sobel con PyTorch (MPS)")

    try:
        validate_params(args.image_path, args.workers)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS no esta disponible en este entorno/dispositivo")

    gray_image = load_grayscale_image(args.image_path)

    start = perf_counter()
    result = sobel_torch(gray_image, torch.device("mps"))
    if hasattr(torch, "mps"):
        torch.mps.synchronize()
    elapsed = perf_counter() - start

    output_path = save_output_image(result, args.image_path, "pytorch_mps")
    print_result(
        "pytorch(mps)",
        args.workers,
        args.image_path,
        gray_image.shape,
        elapsed,
        image_checksum(result),
        output_path,
    )


if __name__ == "__main__":
    main()
