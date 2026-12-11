# N cuerpos con Barnes-Hut en cuatro versiones paralelas

Simulación gravitacional de N partículas con el algoritmo de Barnes-Hut (octree, criterio de apertura θ, integración *leapfrog*) y su paralelización con OpenMP, MPI, Python (NumPy + `multiprocessing`) y CUDA. Las partículas se ordenan por clave de Morton para mejorar la localidad y construir el árbol sin inserciones.

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `secuencial/` | Versión de referencia en C (`nbody_seq`) |
| `openmp/` | C con OpenMP: tareas para el árbol, reparto dinámico de las fuerzas |
| `mpi/` | C con MPI: reparto por rangos de Morton y árbol esencial (LET) |
| `python/` | NumPy y procesos, árbol en memoria compartida |
| `cuda/` | CUDA (`nbody_cuda.cu`), notebook de Colab ejecutado y resultados |
| `herramientas/` | Generador de datos y script de mediciones |
| `informe/` | Informe en PDF |

## Preparación

```bash
./preparar_entorno.sh              # crea .venv-py (NumPy) y .venv-mpi (MPICH) dentro del proyecto
make -C secuencial && make -C openmp && make -C mpi
.venv-py/bin/python herramientas/generar_datos.py uniforme 20000 -o datos/u20k.txt
```

Formato de entrada: una partícula por fila, `x y z vx vy vz m`.

## Uso

```bash
secuencial/nbody_seq simular|verificar datos/u20k.txt [--theta 0.5] [--eps 0.05] [--dt 0.001] [--pasos 100]
openmp/nbody_omp simular datos/u20k.txt --hilos 4 [--sched static|dynamic|guided] [--chunk 64]
.venv-mpi/bin/mpiexec -bind-to core -n 4 mpi/nbody_mpi simular datos/u20k.txt [--balance tiempo|costo|cantidad]
.venv-py/bin/python python/nbody_mp.py simular datos/u20k.txt --procesos 4 [--arbol compartido|reconstruir|pickle]
```

CUDA: abrir `cuda/nbody_cuda_colab_output.ipynb` en Google Colab con una GPU T4. Opciones: `--recorrido hilo|warp`, `--asignacion morton|aleatoria`, `--bloque 128`. Para probar la lógica sin GPU: `make -C cuda cpu`.

## Verificación

`verificar` compara las fuerzas del árbol con la suma directa O(N²): con θ = 0 deben coincidir (error < 10⁻⁹). Las versiones de C, OpenMP y MPI producen el mismo estado final; Python coincide hasta el redondeo; CUDA con recorrido por hilo conserva la misma deriva de energía.

## Resultados (N = 20 000, θ = 0,5, 100 pasos)

| Versión | Tiempo | Speedup |
| --- | --- | --- |
| C secuencial | 11,2 s | 1,0× |
| OpenMP, 4 hilos | 2,9 s | 3,8× |
| MPI, 4 procesos | 3,9 s | 2,9× |
| Python secuencial / 4 procesos | 81,9 s / 41,5 s | 2,0× |
| CUDA (T4, Colab), por hilo / por warp | 0,29 s / 0,22 s | — |

CPU medida en un Ryzen 3 5300U (4 núcleos, 8 hilos lógicos) con el equipo en uso. Las mediciones se reproducen con `herramientas/medir.py`; las de GPU, con el notebook. El análisis completo está en `informe/Informe_final.pdf`.
