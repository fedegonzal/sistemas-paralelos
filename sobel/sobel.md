# Ejercicio: Filtro Sobel en Paralelo

## Objetivo
Aplicar el operador Sobel sobre una imagen en escala de grises y comparar distintas implementaciones:

1. Secuencial
2. Threading
3. Multiprocessing
4. Numpy vectorizado
5. Numba serial
6. Numba parallel
7. PyTorch CPU
8. PyTorch MPS
9. PyTorch CUDA

## Problema
Dada una imagen, calcular los gradientes horizontal y vertical con Sobel y generar una imagen de bordes.

## Scripts
- sobel_secuential.py
- sobel_threading.py
- sobel_multiprocessing.py
- sobel_numpy.py
- sobel_numba_serial.py
- sobel_numba.py
- sobel_pytorch_cpu.py
- sobel_pytorch_mps.py
- sobel_pytorch_cuda.py
- sobel_lib.py
- run_sobel_examples.py

## Parametros
Todos los scripts usan la misma interfaz:

```bash
python sobel_secuential.py --image PATH --workers N [--stop-on-error]
```

Ejemplo:

```bash
python sobel_secuential.py --image dog.jpg --workers 1
python sobel_threading.py --image dog.jpg --workers 4
python sobel_multiprocessing.py --image dog.jpg --workers 4
python sobel_numpy.py --image dog.jpg --workers 4
python sobel_numba_serial.py --image dog.jpg --workers 4
python sobel_numba.py --image dog.jpg --workers 4
python sobel_pytorch_cpu.py --image dog.jpg --workers 4
python sobel_pytorch_mps.py --image dog.jpg --workers 4
python sobel_pytorch_cuda.py --image dog.jpg --workers 4
```

Para ejecutar todos:

```bash
python run_sobel_examples.py --image dog.jpg --workers 4 [--stop-on-error]
```

## Salida esperada
Cada script imprime:
- modo
- workers
- ruta de imagen
- resolucion
- checksum
- tiempo de ejecucion
- ruta de salida

La imagen de salida se guarda junto a la original con sufijo por modo.
