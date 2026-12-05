# Python SIEMPRE del entorno aislado del proyecto (../preparar_entorno.sh)
PY ?= $(CURDIR)/../.venv-py/bin/python

# MPI instalado localmente en ../.venv-mpi (pip install mpich). Si hay MPI del sistema:
#   make MPICC=mpicc MPIEXEC=mpiexec
MPICC   ?= $(CURDIR)/../.venv-mpi/bin/mpicc
MPIEXEC ?= $(CURDIR)/../.venv-mpi/bin/mpiexec
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra

nbody_mpi: nbody_mpi.c
	$(MPICC) $(CFLAGS) -o $@ $< -lm

test: nbody_mpi | $(PY)
	@mkdir -p ../datos
	$(PY) ../herramientas/generar_datos.py uniforme 1000 -o ../datos/prueba_1k.txt
	$(MPIEXEC) -n 4 ./nbody_mpi verificar ../datos/prueba_1k.txt

clean:
	rm -f nbody_mpi

$(PY):
	../preparar_entorno.sh
