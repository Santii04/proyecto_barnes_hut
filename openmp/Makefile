# Python SIEMPRE del entorno aislado del proyecto (../preparar_entorno.sh)
PY ?= $(CURDIR)/../.venv-py/bin/python

CC     ?= gcc
CFLAGS ?= -O2 -std=c11 -fopenmp -Wall -Wextra

nbody_omp: nbody_omp.c
	$(CC) $(CFLAGS) -o $@ $< -lm

# Prueba rápida de correctitud con 4 hilos
test: nbody_omp | $(PY)
	@mkdir -p ../datos
	$(PY) ../herramientas/generar_datos.py uniforme 1000 -o ../datos/prueba_1k.txt
	OMP_NUM_THREADS=4 ./nbody_omp verificar ../datos/prueba_1k.txt

clean:
	rm -f nbody_omp

$(PY):
	../preparar_entorno.sh
