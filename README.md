# Ejercicios de Paralelismo en Python

Este directorio contiene ejercicios para comparar ejecucion secuencial y paralela en Python.

Objetivos:
- Resolver el mismo problema con distintos modelos de ejecucion.
- Mantener una interfaz comun para comparar resultados y tiempos.
- Analizar diferencias entre enfoques CPU-bound.

Incluye dos bloques:
- Factoriales: trabajo sobre listas de enteros.
- Matrix dot: multiplicacion de matrices NxN.
- Sobel: deteccion de bordes sobre imagenes.

## Archivos

- `secuential.py`: version secuencial (baseline).
- `factorial_threadpoolexecutor.py`: paralelo con `ThreadPoolExecutor`.
- `factorial_processpoolexecutor.py`: paralelo con `ProcessPoolExecutor`.
- `factorial_multiprocessing.py`: paralelo con `multiprocessing.Pool`.
- `factorial_threading.py`: paralelo con `threading` manual.
- `factorial_lib.py`: funciones compartidas.
- `factorial.md`: enunciado para estudiantes.

### Matrix dot (NxN)

- `matrix/matrix_dot_secuential.py`: version secuencial.
- `matrix/matrix_dot_threading.py`: paralelo con `threading` manual.
- `matrix/matrix_dot_multiprocessing.py`: paralelo con `multiprocessing.Pool`.
- `matrix/matrix_dot_numpy.py`: multiplicacion con `numpy.matmul`.
- `matrix/matrix_dot_numba_serial.py`: multiplicacion con `numba.njit(parallel=False)`.
- `matrix/matrix_dot_numba.py`: multiplicacion con `numba.njit(parallel=True)`.
- `matrix/matrix_dot_pytorch_cpu.py`: multiplicacion con `torch.matmul` en CPU.
- `matrix/matrix_dot_pytorch_mps.py`: multiplicacion con `torch.matmul` en Apple MPS.
- `matrix/matrix_dot_pytorch_cuda.py`: multiplicacion con `torch.matmul` en CUDA.
- `matrix/matrix_dot_lib.py`: generacion reproducible y utilidades compartidas.
- `matrix/run_matrix_examples.py`: ejecuta todos los ejemplos con los mismos parametros.

### Sobel (imagenes)

- `sobel/sobel_secuential.py`: version secuencial.
- `sobel/sobel_threading.py`: paralelo con `threading` manual.
- `sobel/sobel_multiprocessing.py`: paralelo con `multiprocessing.Pool`.
- `sobel/sobel_numpy.py`: version vectorizada con `numpy`.
- `sobel/sobel_numba_serial.py`: version compilada con `numba.njit(parallel=False)`.
- `sobel/sobel_numba.py`: version compilada con `numba.njit(parallel=True)`.
- `sobel/sobel_pytorch_cpu.py`: version con PyTorch en CPU.
- `sobel/sobel_pytorch_mps.py`: version con PyTorch en Apple MPS.
- `sobel/sobel_pytorch_cuda.py`: version con PyTorch en CUDA.
- `sobel/sobel_lib.py`: utilidades compartidas (carga de imagen, Sobel, checksum, reporte).
- `sobel/run_sobel_examples.py`: ejecuta todos los ejemplos con los mismos parametros.

## Requisitos

- Python 3.10+ (recomendado usar el entorno virtual del proyecto).

## Como ejecutar

Desde la raiz del repo:

```bash
source venv/bin/activate
cd factorial
```

Ejecutar baseline secuencial:

```bash
python secuential.py --workers 1
```

Ejecutar variantes paralelas:

```bash
python factorial_threadpoolexecutor.py --workers 4
python factorial_processpoolexecutor.py --workers 4
python factorial_multiprocessing.py --workers 4
python factorial_threading.py --workers 4
```

Matrix dot (NxN):

```bash
cd ../matrix
python matrix_dot_secuential.py --workers 1 --complexity 256
python matrix_dot_threading.py --workers 4 --complexity 256
python matrix_dot_multiprocessing.py --workers 4 --complexity 256
python matrix_dot_numpy.py --workers 4 --complexity 256
python matrix_dot_numba_serial.py --workers 4 --complexity 256
python matrix_dot_numba.py --workers 4 --complexity 256
python matrix_dot_pytorch_cpu.py --workers 4 --complexity 256
python matrix_dot_pytorch_mps.py --workers 4 --complexity 256
python matrix_dot_pytorch_cuda.py --workers 4 --complexity 256
```

Sobel (imagenes):

```bash
cd ../sobel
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

Ejecutar todos los ejemplos Sobel con una sola llamada:

```bash
python run_sobel_examples.py --image dog.jpg --workers 4 [--stop-on-error]
```

Ejecutar todos los ejemplos matrix con una sola llamada:

```bash
python run_matrix_examples.py --workers 4 --complexity 256
```

## Entrada personalizada (opcional)

Todos los scripts aceptan `--numbers` como lista separada por comas:

```bash
python secuential.py --numbers 5,7,10 --workers 1
python factorial_processpoolexecutor.py --numbers 5,7,10 --workers 4
```

Si no se envia `--numbers`, se usa una lista por defecto reproducible definida en `factorial_lib.py`.

Para matrix dot:
- `--complexity` define N para matrices `NxN`.
- La semilla es fija para comparabilidad entre variantes.
- Todas las variantes reportan `Checksum` para verificar igualdad de resultado.

## Que comparar en clase

- `Tiempo (segundos)` entre variantes.
- `Promedio final (2 decimales)` para verificar que todas den el mismo resultado.
- Diferencias entre hilos y procesos en una tarea CPU-bound.
