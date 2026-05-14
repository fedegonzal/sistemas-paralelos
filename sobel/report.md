# Reporte de Benchmark de Sobel

Este benchmark compara multiples enfoques para aplicar el filtro Sobel sobre una imagen en escala de grises (secuential, threading, multiprocessing, NumPy, Numba y PyTorch), bajo la misma entrada, para analizar el impacto del paralelismo en una carga CPU-bound de procesamiento de imagenes.

## Configuracion

- Imagen evaluada: woman-kid.jpg
- Resolucion: 5575x3717
- Scripts evaluados: secuential, threading, multiprocessing.Pool, numpy, numba.njit(parallel=False), numba.njit(parallel=True), pytorch(cpu), pytorch(mps), pytorch(cuda)
- Entorno Python: .venv
- Hardware detectado: 10 nucleos fisicos / 10 nucleos logicos
- Mejor resultado: las filas con negritas indican el menor tiempo (mayor speed-up) de cada tabla.
- Performance: porcentaje de eficiencia `((speedup / cores) * 100)`, usando `cores = workers` de cada ejecución.

## Ejecución: workers=1, resolucion=5575x3717

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 33.494058 | 269957106 | 1.00x | 100.00% |
| threading | 34.247642 | 269957106 | 0.98x | 97.80% |
| multiprocessing.Pool | 34.850197 | 269957106 | 0.96x | 96.11% |
| numpy | 0.254844 | 269957106 | 131.43x | 13142.97% |
| **numba.njit(parallel=False)** | 0.109673 | 269957106 | 305.40x | 30539.93% |
| numba.njit(parallel=True) | 0.285010 | 269957106 | 117.52x | 11751.89% |
| **pytorch(cpu)** | 0.108927 | 269957106 | 307.49x | 30749.09% |
| pytorch(mps) | 0.507260 | 269957106 | 66.03x | 6602.94% |
| pytorch(cuda) | N/A | N/A | N/A | N/A |

## Ejecución: workers=4, resolucion=5575x3717

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 33.781524 | 269957106 | 1.00x | 25.00% |
| threading | 33.741011 | 269957106 | 1.00x | 25.03% |
| multiprocessing.Pool | 10.648173 | 269957106 | 3.17x | 79.31% |
| numpy | 0.199406 | 269957106 | 169.41x | 4235.27% |
| **numba.njit(parallel=False)** | 0.110054 | 269957106 | 306.95x | 7673.85% |
| numba.njit(parallel=True) | 0.267121 | 269957106 | 126.47x | 3161.63% |
| **pytorch(cpu)** | 0.109094 | 269957106 | 309.66x | 7741.38% |
| pytorch(mps) | 0.263285 | 269957106 | 128.31x | 3207.70% |
| pytorch(cuda) | N/A | N/A | N/A | N/A |

## Ejecución: workers=10, resolucion=5575x3717

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 33.989753 | 269957106 | 1.00x | 10.00% |
| threading | 34.263918 | 269957106 | 0.99x | 9.92% |
| multiprocessing.Pool | 7.489391 | 269957106 | 4.54x | 45.38% |
| numpy | 0.186119 | 269957106 | 182.62x | 1826.24% |
| **numba.njit(parallel=False)** | 0.109903 | 269957106 | 309.27x | 3092.70% |
| numba.njit(parallel=True) | 0.269794 | 269957106 | 125.98x | 1259.84% |
| **pytorch(cpu)** | 0.097227 | 269957106 | 349.59x | 3495.92% |
| pytorch(mps) | 0.214864 | 269957106 | 158.19x | 1581.92% |
| pytorch(cuda) | N/A | N/A | N/A | N/A |

## Ejecución: workers=16, resolucion=5575x3717

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 33.743230 | 269957106 | 1.00x | 6.25% |
| threading | 34.318019 | 269957106 | 0.98x | 6.15% |
| multiprocessing.Pool | 8.294807 | 269957106 | 4.07x | 25.42% |
| numpy | 0.189272 | 269957106 | 178.28x | 1114.24% |
| **numba.njit(parallel=False)** | 0.109538 | 269957106 | 308.05x | 1925.32% |
| numba.njit(parallel=True) | N/A | N/A | N/A | N/A |
| pytorch(cpu) | N/A | N/A | N/A | N/A |
| pytorch(mps) | N/A | N/A | N/A | N/A |
| pytorch(cuda) | N/A | N/A | N/A | N/A |

## Conclusiones

- En todas las ejecuciones exitosas, el checksum fue identico entre metodos, por lo que los resultados son correctos y comparables.
- `threading` no aporta mejoras relevantes en esta carga CPU-bound y se mantiene cercano al tiempo secuential.
- `multiprocessing.Pool` mejora cuando hay paralelismo real (`workers=4`, `10`, `16`), aunque con overhead de procesos.
- `numpy`, `numba` y `pytorch` concentran los mejores tiempos absolutos para esta imagen.
- `pytorch(cuda)` figura como N/A porque CUDA no estuvo disponible en el entorno medido.
- `numba.njit(parallel=True)` con `workers=16` fallo por limite de hilos del runtime (`1..10`) en este hardware, por eso aparecen N/A en ese bloque para metodos posteriores.

Por que `numba.njit(parallel=True)` puede ser mas lento que `parallel=False` en este caso:
- Hay overhead de paralelizacion (creacion/planificacion/sincronizacion de hilos) que no siempre se amortiza.
- El filtro Sobel suele quedar limitado por ancho de banda de memoria/cache y no por computo puro.
- El reparto por filas con `prange` puede introducir costos de scheduling y menor localidad efectiva.
- En este hardware/runtime, el backend paralelo de Numba no escala linealmente para este patron.
- Cuando la carga por iteracion es relativamente corta, el costo fijo del paralelismo pesa mas.
- El escalado con mas workers no es lineal: a partir de cierto punto, la mejora se reduce por costos de sincronizacion, memoria y limites del runtime.
