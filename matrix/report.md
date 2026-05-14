# Reporte de Benchmark de Producto de Matrices

Este benchmark compara multiples enfoques para multiplicacion de matrices (sequential, threading, multiprocessing, NumPy y Numba) bajo las mismas entradas reproducibles, para ilustrar compromisos de performance en cargas ligadas a CPU y ofrecer una base didactica para discutir paralelismo vs optimizacion compilada.

## Configuracion

- Seed: 2026
- Scripts evaluados: secuential, threading, multiprocessing.Pool, numpy.matmul, numba.njit(parallel=False), numba.njit(parallel=True)
- Entorno Python: .venv
- Hardware detectado: 10 nucleos fisicos / 10 nucleos logicos
- Mejor resultado: las filas con negritas indican el menor tiempo (mayor speed-up) de cada tabla.
- Performance: porcentaje de eficiencia `((speedup / cores) * 100)`, usando `cores = workers` de cada ejecucion.

## Ejecución: workers=1, complexity=512

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 4.212382 | 328633000882 | 1.00x | 100.00% |
| secuential(transposed) | 3.517948 | 328633000882 | 1.20x | 119.74% |
| threading | 3.966263 | 328633000882 | 1.06x | 106.20% |
| multiprocessing.Pool | 4.093632 | 328633000882 | 1.03x | 102.90% |
| multiprocessing.Pool(transposed) | 3.185294 | 328633000882 | 1.32x | 132.25% |
| numpy.matmul | 0.437692 | 328633000882 | 9.62x | 962.30% |
| **numba.njit(parallel=False)** | 0.108614 | 328633000882 | 38.78x | 3878.40% |
| **numba.njit(parallel=True)** | 0.105990 | 328633000882 | 39.74x | 3974.20% |

## Ejecución: workers=1, complexity=1024

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 32.168791 | 2630080726138 | 1.00x | 100.00% |
| secuential(transposed) | 27.556986 | 2630080726138 | 1.17x | 116.74% |
| threading | 32.299553 | 2630080726138 | 1.00x | 99.60% |
| multiprocessing.Pool | 32.388828 | 2630080726138 | 0.99x | 99.30% |
| multiprocessing.Pool(transposed) | 24.865785 | 2630080726138 | 1.29x | 129.37% |
| numpy.matmul | 1.394568 | 2630080726138 | 23.07x | 2307.00% |
| **numba.njit(parallel=False)** | 0.899995 | 2630080726138 | 35.74x | 3574.30% |
| **numba.njit(parallel=True)** | 0.896665 | 2630080726138 | 35.87x | 3587.60% |

## Ejecución: workers=4, complexity=512

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 3.821397 | 328633000882 | 1.00x | 25.00% |
| secuential(transposed) | 3.478732 | 328633000882 | 1.10x | 27.46% |
| threading | 3.894378 | 328633000882 | 0.98x | 24.50% |
| multiprocessing.Pool | 1.434191 | 328633000882 | 2.66x | 66.50% |
| multiprocessing.Pool(transposed) | 0.978086 | 328633000882 | 3.91x | 97.68% |
| numpy.matmul | 0.186650 | 328633000882 | 20.47x | 511.80% |
| numba.njit(parallel=False) | 0.099413 | 328633000882 | 38.44x | 961.00% |
| **numba.njit(parallel=True)** | 0.036221 | 328633000882 | 105.50x | 2637.50% |

## Ejecución: workers=4, complexity=1024

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 31.844610 | 2630080726138 | 1.00x | 25.00% |
| secuential(transposed) | 27.548267 | 2630080726138 | 1.16x | 28.90% |
| threading | 32.422021 | 2630080726138 | 0.98x | 24.50% |
| multiprocessing.Pool | 10.178479 | 2630080726138 | 3.13x | 78.30% |
| multiprocessing.Pool(transposed) | 7.361694 | 2630080726138 | 4.33x | 108.14% |
| numpy.matmul | 1.386387 | 2630080726138 | 22.97x | 574.20% |
| numba.njit(parallel=False) | 0.946667 | 2630080726138 | 33.64x | 841.00% |
| **numba.njit(parallel=True)** | 0.296806 | 2630080726138 | 107.29x | 2682.20% |

## Ejecución: workers=10, complexity=1024

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 34.027587 | 2630080726138 | 1.00x | 10.00% |
| secuential(transposed) | 27.589569 | 2630080726138 | 1.23x | 12.33% |
| threading | 32.315012 | 2630080726138 | 1.05x | 10.50% |
| multiprocessing.Pool | 7.977547 | 2630080726138 | 4.27x | 42.70% |
| multiprocessing.Pool(transposed) | 4.752497 | 2630080726138 | 7.16x | 71.60% |
| numpy.matmul | 1.384616 | 2630080726138 | 24.57x | 245.70% |
| numba.njit(parallel=False) | 0.867341 | 2630080726138 | 39.23x | 392.30% |
| **numba.njit(parallel=True)** | 0.280510 | 2630080726138 | 121.31x | 1213.10% |

## Ejecución: workers=16, complexity=1024

| Metodo | Tiempo (s) | Checksum | Speed-up | Performance (%) |
|---|---:|---:|---:|---:|
| secuential | 32.600922 | 2630080726138 | 1.00x | 6.20% |
| secuential(transposed) | 27.669640 | 2630080726138 | 1.18x | 7.36% |
| threading | 32.900088 | 2630080726138 | 0.99x | 6.20% |
| multiprocessing.Pool | 8.609713 | 2630080726138 | 3.79x | 23.70% |
| multiprocessing.Pool(transposed) | 4.863232 | 2630080726138 | 6.70x | 41.90% |
| numpy.matmul | 1.385942 | 2630080726138 | 23.52x | 147.00% |
| **numba.njit(parallel=False)** | 0.861663 | 2630080726138 | 37.83x | 236.40% |
| numba.njit(parallel=True) | N/A | N/A | N/A | N/A |

## Conclusiones

- En todas las ejecuciones exitosas, el checksum fue identico entre metodos, por lo que los resultados son correctos y comparables.
- `threading` no aporta mejoras relevantes en esta carga CPU-bound; con `workers=1` y `workers=4` se mantiene cercano al tiempo secuential.
- `multiprocessing.Pool` mejora cuando hay paralelismo real (`workers=4`, `10`, `16`), pero con `workers=1` queda practicamente igual o levemente peor por overhead de procesos.
- `numpy.matmul` ofrece una aceleracion grande y estable en todos los escenarios, con tiempos muy por debajo de secuential.
- `numba` (serial y parallel) concentra los mejores tiempos absolutos; en este conjunto, `numba.njit(parallel=True)` es el mejor en todas las ejecuciones donde no falla.
- `numba.njit(parallel=False)` es mas rapido que el baseline secuential porque compila los bucles de Python a codigo nativo optimizado (eliminando gran parte del overhead del interprete), aun sin paralelismo.
- Las versiones transpuestas (`secuential(transposed)` y `multiprocessing.Pool(transposed)`) mejoran consistentemente frente a sus equivalentes no transpuestos por una mejor localidad de memoria.
- El escalado con mas workers no es lineal: a partir de cierto punto, la mejora se reduce por costos de sincronizacion, memoria y limites del runtime.
- El indicador de performance puede superar 100% porque el speed-up se compara contra la version secuential en Python puro, mientras que `numpy` y `numba` usan implementaciones nativas optimizadas.
