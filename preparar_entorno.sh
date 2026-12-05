#!/usr/bin/env bash
# Crea los entornos AISLADOS del proyecto. Todo queda dentro de esta carpeta; no instala nada global
# ni deja caché de pip (--no-cache-dir). El python3 del sistema solo se usa para crear los entornos.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv-py/bin/python ]  || python3 -m venv .venv-py
.venv-py/bin/python  -m pip install -q --no-cache-dir --disable-pip-version-check -r python/requirements.txt
[ -x .venv-mpi/bin/python ] || python3 -m venv .venv-mpi
.venv-mpi/bin/python -m pip install -q --no-cache-dir --disable-pip-version-check -r mpi/requirements.txt
mkdir -p datos
echo "Entornos listos: .venv-py (NumPy) y .venv-mpi (MPICH)"
