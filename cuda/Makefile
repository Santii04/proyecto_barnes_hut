# Prueba de la LÓGICA en CPU con g++ (sin GPU ni CUDA). En Colab se compila con nvcc (ver README).
CXX ?= g++
PY  ?= $(CURDIR)/../.venv-py/bin/python
EMU  = -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -x c++ -include emulacion/emul.h -Iemulacion

cpu: .build/cpu_double .build/cpu_float
.build/cpu_double: nbody_cuda.cu emulacion/emul.h
	@mkdir -p .build
	$(CXX) $(EMU) -DDOBLE nbody_cuda.cu -o $@
.build/cpu_float: nbody_cuda.cu emulacion/emul.h
	@mkdir -p .build
	$(CXX) $(EMU) nbody_cuda.cu -o $@

notebook: | $(PY)
	$(PY) crear_notebook.py

clean:
	rm -rf .build

$(PY):
	../preparar_entorno.sh
