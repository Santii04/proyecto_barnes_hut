# Python SIEMPRE del entorno aislado del proyecto (../preparar_entorno.sh)
PY ?= $(CURDIR)/../.venv-py/bin/python

CC     ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

nbody_seq: nbody_seq.c
	$(CC) $(CFLAGS) -o $@ $< -lm

# Prueba rápida de correctitud: genera datos pequeños y compara con la suma directa.
test: nbody_seq | $(PY)
	@mkdir -p ../datos
	$(PY) ../herramientas/generar_datos.py uniforme 1000 -o ../datos/prueba_1k.txt
	./nbody_seq verificar ../datos/prueba_1k.txt

clean:
	rm -f nbody_seq

$(PY):
	../preparar_entorno.sh
