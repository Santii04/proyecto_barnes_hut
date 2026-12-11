#!/usr/bin/env python3
"""
Mediciones de las versiones de CPU (secuencial, OpenMP, MPI, Python) en un solo comando.

Antes de lanzarlo: cierre navegador y demás programas. Las corridas se INTERCALAN (una ronda de
todas las configuraciones, luego otra) y se reporta la MEDIANA y el mínimo de cada una.

Uso (desde proyecto_barnes_hut/):
  .venv-py/bin/python herramientas/medir.py                     # escalado, N=20000, ~10 min
  .venv-py/bin/python herramientas/medir.py --oficial           # además, 100 pasos de cada versión (~3 min más)
  .venv-py/bin/python herramientas/medir.py --n 3000 --pasos 3 --pasos-python 2 --reps 1 --forzar   # prueba rápida
Resultados: pantalla y datos/mediciones_AAAAMMDD_HHMM.csv
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PY = RAIZ / ".venv-py" / "bin" / "python"
MPIEXEC = RAIZ / ".venv-mpi" / "bin" / "mpiexec"
GEN = RAIZ / "herramientas" / "generar_datos.py"


def construir():
    for carpeta, binario in (("secuencial", "nbody_seq"), ("openmp", "nbody_omp"), ("mpi", "nbody_mpi")):
        if not (RAIZ / carpeta / binario).exists():
            subprocess.run(["make", "-s", "-C", str(RAIZ / carpeta), binario], check=True)


def resumen(cmd, timeout):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=RAIZ)
    lin = [l for l in r.stdout.splitlines() if l.startswith("RESUMEN")]
    if r.returncode or not lin:
        raise RuntimeError(f"falló: {' '.join(map(str, cmd))}\n{r.stdout[-500:]}\n{r.stderr[-500:]}")
    return lin[-1].split(",")


def configuraciones(a, datos):
    """(familia, etiqueta, procesos, comando, columna_desbalance)"""
    L, n = [], str(a.pasos)
    L.append(("C", "secuencial", 1, [RAIZ / "secuencial/nbody_seq", "simular", datos, "--pasos", n, "--energia", "no"], None))
    for h in (1, 2, 4, 8):
        L.append(("C", f"OpenMP {h} hilos", h, [RAIZ / "openmp/nbody_omp", "simular", datos, "--pasos", n, "--energia", "no", "--hilos", h], 14))
    for p in (1, 2, 4, 8):
        L.append(("C", f"MPI {p} procesos", p, [MPIEXEC, "-bind-to", "core", "-n", p, RAIZ / "mpi/nbody_mpi", "simular", datos,
                                                   "--pasos", n, "--energia", "no"], 13))
    pp = str(a.pasos_python)
    L.append(("Py", "Python secuencial", 1, [PY, RAIZ / "python/nbody_mp.py", "simular", datos, "--pasos", pp, "--energia", "no"], None))
    for p in (1, 2, 4, 8):
        L.append(("Py", f"Python {p} procesos", p, [PY, RAIZ / "python/nbody_mp.py", "simular", datos, "--pasos", pp, "--energia", "no",
                                                    "--procesos", p], 14))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--pasos", type=int, default=20, help="pasos para las versiones en C")
    ap.add_argument("--pasos-python", type=int, default=5, dest="pasos_python")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--oficial", action="store_true", help="añade una corrida de 100 pasos de cada versión")
    ap.add_argument("--forzar", action="store_true", help="medir aunque la máquina esté ocupada")
    a = ap.parse_args()

    for f in (PY, MPIEXEC):
        if not f.exists():
            sys.exit(f"falta {f}: ejecute ./preparar_entorno.sh")
    construir()
    (RAIZ / "datos").mkdir(exist_ok=True)
    datos = str(RAIZ / "datos" / f"uniforme_{a.n}.txt")
    if not Path(datos).exists():
        subprocess.run([PY, GEN, "uniforme", str(a.n), "-o", datos], check=True, capture_output=True)

    carga = os.getloadavg()[0]
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    print(f"CPU: {cpu} | CPU lógicas: {os.cpu_count()} | carga media (1 min): {carga:.2f}")
    if carga > 1.5 and not a.forzar:
        sys.exit("La máquina está ocupada (carga > 1,5). Cierre el navegador y otros programas, espere un minuto "
                 "y reintente; o use --forzar (las cifras no serán fiables).")

    conf = configuraciones(a, datos)
    tiempos = {c[1]: [] for c in conf}
    desb = {c[1]: [] for c in conf}
    inicio = time.time()
    for ronda in range(a.reps):
        for fam, et, p, cmd, col in conf:
            try:
                f = resumen([str(x) for x in cmd], timeout=900)
            except Exception as e:                      # una configuración que falla no tumba el resto
                print(f"  [ronda {ronda + 1}] {et}: {str(e).splitlines()[0]}")
                continue
            tiempos[et].append(float(f[5]))
            if col is not None:
                desb[et].append(float(f[col]))
        print(f"  ronda {ronda + 1}/{a.reps} lista ({time.time() - inicio:.0f} s)", flush=True)

    filas = []
    base = {"C": statistics.median(tiempos["secuencial"]) if tiempos["secuencial"] else None,
            "Py": statistics.median(tiempos["Python secuencial"]) if tiempos["Python secuencial"] else None}
    print(f"\nN={a.n}, θ=0.5 | C: {a.pasos} pasos | Python: {a.pasos_python} pasos | mediana de {a.reps} (mín–máx)")
    print(f"{'configuración':<22}{'mediana':>9}{'mín':>8}{'máx':>8}{'speedup':>9}{'efic.':>7}{'desbal.':>9}")
    for fam, et, p, cmd, col in conf:
        t = tiempos[et]
        if not t:
            continue
        med = statistics.median(t)
        sp = base[fam] / med if base[fam] else float("nan")
        ef = sp / p if p else float("nan")
        d = statistics.median(desb[et]) if desb[et] else float("nan")
        print(f"{et:<22}{med:>8.2f}s{min(t):>7.2f}s{max(t):>7.2f}s{sp:>8.2f}x{ef * 100:>6.0f}%{d:>9.3f}")
        filas.append(dict(version=et, n=a.n, pasos=a.pasos if fam == "C" else a.pasos_python, procesos=p, mediana=med,
                          minimo=min(t), maximo=max(t), speedup=sp, eficiencia=ef, desbalance=d, corridas=len(t)))
    print("(speedup: C contra el secuencial en C; Python contra el secuencial en Python)")

    if a.oficial:
        print("\n== Caso oficial: 100 pasos, una corrida de cada una (con energía)")
        ofi = [("secuencial C", [RAIZ / "secuencial/nbody_seq", "simular", datos]),
               ("OpenMP 4 hilos", [RAIZ / "openmp/nbody_omp", "simular", datos, "--hilos", "4"]),
               ("MPI 4 procesos", [MPIEXEC, "-bind-to", "core", "-n", "4", RAIZ / "mpi/nbody_mpi", "simular", datos]),
               ("Python secuencial", [PY, RAIZ / "python/nbody_mp.py", "simular", datos]),
               ("Python 4 procesos", [PY, RAIZ / "python/nbody_mp.py", "simular", datos, "--procesos", "4"])]
        for et, cmd in ofi:
            f = resumen([str(x) for x in cmd], timeout=1200)
            deriva = f[10] if et.startswith("secuencial") or et.startswith("OpenMP") else (f[11] if et.startswith(("MPI", "Python")) else "")
            print(f"{et:<20}{float(f[5]):>9.2f} s   deriva de energía {deriva}")
            filas.append(dict(version="oficial " + et, n=a.n, pasos=100, procesos="", mediana=float(f[5]), minimo="", maximo="",
                              speedup="", eficiencia="", desbalance="", corridas=1))

    salida = RAIZ / "datos" / f"mediciones_{time.strftime('%Y%m%d_%H%M')}.csv"
    with open(salida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"\nguardado: {salida.relative_to(RAIZ)}   (carga media al terminar: {os.getloadavg()[0]:.2f})")


if __name__ == "__main__":
    main()
