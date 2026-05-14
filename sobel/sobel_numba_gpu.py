import math
from time import perf_counter

import numpy as np
from PIL import Image

from numba import cuda


gx_kernel = (
    (-1, 0, 1),
    (-2, 0, 2),
    (-1, 0, 1),
)
gy_kernel = (
    (1, 2, 1),
    (0, 0, 0),
    (-1, -2, -1),
)

# Leer aqui por que https://chatgpt.com/share/69fd7f9e-9808-83eb-9177-a080206c3b53
THREADS_PER_BLOCK = (16, 16)


@cuda.jit
def rgb_to_gray_cuda(rgb: np.ndarray, gray: np.ndarray) -> None:
    # Cada hilo obtiene una coordenada (y, x) unica en una grilla 2D.
    y, x = cuda.grid(2)
    h = rgb.shape[0]
    w = rgb.shape[1]

    if y < h and x < w:
        # Un hilo procesa un solo pixel: no hay for en Python porque
        # el recorrido completo lo hacen miles de hilos en paralelo.
        r = float(rgb[y, x, 0])
        g = float(rgb[y, x, 1])
        b = float(rgb[y, x, 2])

        i = int(0.299 * r + 0.587 * g + 0.114 * b)
        i = 0 if i < 0 else 255 if i > 255 else i

        gray[y, x] = i


@cuda.jit
def sobel_cuda(gray: np.ndarray, out: np.ndarray) -> None:
    # Igual que en rgb_to_gray_cuda: cada hilo trabaja sobre un pixel (y, x).
    y, x = cuda.grid(2)
    h, w = gray.shape

    if 0 < y < (h - 1) and 0 < x < (w - 1):
        gx = 0
        gy = 0

        # Estos for NO recorren toda la imagen: solo la vecindad 3x3
        # del pixel actual asignado a este hilo.
        for ky in range(3):
            for kx in range(3):
                p = int(gray[y + ky - 1, x + kx - 1])
                gx += p * gx_kernel[ky][kx]
                gy += p * gy_kernel[ky][kx]

        mag = int(math.sqrt(gx * gx + gy * gy))
        out[y, x] = 255 if mag > 255 else mag
    elif y < h and x < w:
        out[y, x] = 0


def white_percentage(gray: np.ndarray) -> float:
    total_pixels = gray.size
    white_pixels = np.count_nonzero(gray == 255)
    return float(white_pixels) * 100.0 / float(total_pixels)


# //////////////////////////////////


input_path = "woman-kid.jpg"
output_path = "sobel-woman-kid.jpg"

image = Image.open(input_path).convert("RGB")
width, height = image.size

# Creamos las variables donde trabajaremos
# La asignacion de uint8 es importante
rgb_host = np.asarray(image, dtype=np.uint8)
rgb_device = cuda.to_device(rgb_host)
gray_device = cuda.device_array((height, width), dtype=np.uint8)
sobel_device = cuda.device_array((height, width), dtype=np.uint8)


# con 6000px => blockspergrid_y = (6000 + 16 - 1) // 16 = 375
# con 750px  => blockspergrid_y = (6000 + 16 - 1) // 16 = 47
blockspergrid_y = (height + THREADS_PER_BLOCK[0] - 1) // THREADS_PER_BLOCK[0]
blockspergrid_x = (width + THREADS_PER_BLOCK[1] - 1) // THREADS_PER_BLOCK[1]
blockspergrid = (blockspergrid_y, blockspergrid_x)

# El lanzamiento del kernel define el "for" implicito sobre toda la imagen:
# se crea una grilla de bloques/hilos y cada hilo ejecuta rgb_to_gray_cuda.

# Warmup para evitar contabilizar overhead inicial del primer kernel.
rgb_to_gray_cuda[blockspergrid, THREADS_PER_BLOCK](rgb_device, gray_device)
sobel_cuda[blockspergrid, THREADS_PER_BLOCK](gray_device, sobel_device)
cuda.synchronize()

# Conversion a GRIS y medicion de tiempo
start_gray = perf_counter()
# Mismo kernel, ahora medido: cada hilo toma su (y, x) con cuda.grid(2).
rgb_to_gray_cuda[blockspergrid, THREADS_PER_BLOCK](rgb_device, gray_device)
cuda.synchronize()
elapsed_gray = perf_counter() - start_gray

# Conversion a SOBEL y medicion de tiempo
start_sobel = perf_counter()
# El recorrido global de la imagen sigue siendo implicito por lanzamiento
# del kernel: muchos hilos ejecutan sobel_cuda en paralelo.
sobel_cuda[blockspergrid, THREADS_PER_BLOCK](gray_device, sobel_device)
cuda.synchronize()
elapsed_sobel = perf_counter() - start_sobel

# Movemos el resultado a la CPU
sobel_host = sobel_device.copy_to_host()

Image.fromarray(sobel_host).save(output_path)

total = elapsed_gray + elapsed_sobel
white_pct = white_percentage(sobel_host)

print("Modo: sobel_numba_gpu")
print(f"Input: {input_path}")
print(f"Output: {output_path}")
print(f"Ancho: {width}")
print(f"Alto: {height}")
print(f"Threads por bloque (y, x): {THREADS_PER_BLOCK}")
print(f"Porcentaje de blancos (%): {white_pct:.6f}")
print(f"Tiempo RGB->gris (segundos): {elapsed_gray:.6f}")
print(f"Tiempo Sobel (segundos): {elapsed_sobel:.6f}")
print(f"Tiempo total (segundos): {total:.6f}")


# //////////////////////////////


from PIL import Image
import matplotlib.pyplot as plt

image = Image.open(output_path).convert("RGB")

# show the image
plt.imshow(image)
