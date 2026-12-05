#!/usr/bin/env python3
"""Genera nbody_cuda_colab.ipynb con los fuentes incrustados. Vuelva a ejecutarlo si cambia un fuente.
Solo usa la biblioteca estándar."""
import json
from pathlib import Path

aqui = Path(__file__).resolve().parent
raiz = aqui.parent


def md(texto):
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(True)}


def codigo(texto):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": texto.strip("\n").splitlines(True)}


def archivo(nombre, ruta):
    return codigo(f"%%writefile {nombre}\n" + ruta.read_text(encoding="utf-8"))


UTIL = r'''
import csv, filecmp, statistics, subprocess

CAMPOS = ["_", "modo", "N", "theta", "pasos", "total", "ordenar", "construir", "masas", "recorrido_s",
          "integ", "deriva", "recorrido", "bloque", "precision", "asignacion"]
TODO = []   # todas las corridas, para guardarlas al final

def correr(exe, datos, *args, reps=1, etiqueta=""):
    """Ejecuta 'reps' veces y devuelve la corrida de tiempo total MEDIANO."""
    filas = []
    for _ in range(reps):
        r = subprocess.run([exe, "simular", datos, *map(str, args)], capture_output=True, text=True)
        lineas = [l for l in r.stdout.splitlines() if l.startswith("RESUMEN")]
        if r.returncode or not lineas:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise RuntimeError(f"fallo: {exe} {datos} {args}")
        f = dict(zip(CAMPOS, lineas[-1].split(",")))
        for k in ("total", "ordenar", "construir", "masas", "recorrido_s", "integ", "deriva"):
            f[k] = float(f[k])
        filas.append(f)
    filas.sort(key=lambda f: f["total"])
    m = dict(filas[len(filas) // 2], etiqueta=etiqueta, reps=reps,
             total_min=filas[0]["total"], total_max=filas[-1]["total"])
    TODO.append(m)
    return m

def tabla(filas, columnas=("etiqueta", "N", "recorrido", "asignacion", "bloque", "precision", "total",
                            "ordenar", "construir", "masas", "recorrido_s", "integ", "deriva")):
    def txt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    anchos = [max(len(c), *(len(txt(f.get(c, ""))) for f in filas)) for c in columnas]
    print("  ".join(c.ljust(a) for c, a in zip(columnas, anchos)))
    for f in filas:
        print("  ".join(txt(f.get(c, "")).ljust(a) for c, a in zip(columnas, anchos)))
'''

celdas = [
    md("""
# N cuerpos con Barnes-Hut en CUDA

**Antes de empezar:** *Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)*.

Ejecute las celdas en orden. Lo que se mida aquí va al informe; **anote también el modelo de GPU y de CPU**.
La lógica de este código se validó **emulando CUDA en CPU**; la primera ejecución en GPU real es esta.
"""),
    codigo("!nvidia-smi\n!nvcc --version\n!lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Core'"),
    md("## 1. Fuentes"),
    archivo("nbody_cuda.cu", aqui / "nbody_cuda.cu"),
    archivo("nbody_seq.c", raiz / "secuencial" / "nbody_seq.c"),
    archivo("generar_datos.py", raiz / "herramientas" / "generar_datos.py"),
    md("## 2. Compilar (GPU en float y double; secuencial en C como referencia)"),
    codigo("""
!nvcc -O3 -std=c++17 -o nbody_cuda nbody_cuda.cu
!nvcc -O3 -std=c++17 -DDOBLE -o nbody_cuda_d nbody_cuda.cu
!gcc -O2 -std=c11 -o nbody_seq nbody_seq.c -lm
!ls -l nbody_cuda nbody_cuda_d nbody_seq
"""),
    codigo("""
for t in ["uniforme", "cumulos", "concentrado", "colision", "duplicados"]:
    !python3 generar_datos.py {t} 3000 -o {t}_3k.txt
for n in [20000, 50000, 100000, 200000]:
    !python3 generar_datos.py uniforme {n} -o u{n}.txt
!python3 generar_datos.py cumulos 100000 -o cumulos100k.txt
!python3 generar_datos.py concentrado 100000 -o concentrado100k.txt
"""),
    md("""
## 3. Correctitud (obligatoria: si falla, los tiempos no valen)
Con θ = 0 la fuerza debe coincidir con la suma directa. Se prueban los dos recorridos y las dos precisiones.
"""),
    codigo("""
for t in ["uniforme", "cumulos", "concentrado", "colision", "duplicados"]:
    for exe in ["./nbody_cuda", "./nbody_cuda_d"]:
        for rec in ["hilo", "warp"]:
            print(f"=== {t} {exe} {rec}")
            !{exe} verificar {t}_3k.txt --recorrido {rec}
"""),
    codigo("""
# Estado final de la GPU (double, recorrido por hilo) contra la referencia en C: 20 pasos
for t in ["uniforme", "cumulos", "concentrado"]:
    !./nbody_seq simular {t}_3k.txt --pasos 20 --energia no --salida c_{t}.txt > /dev/null
    !./nbody_cuda_d simular {t}_3k.txt --pasos 20 --energia no --salida g_{t}.txt > /dev/null
    a = [list(map(float, l.split())) for l in open(f"c_{t}.txt")]
    b = [list(map(float, l.split())) for l in open(f"g_{t}.txt")]
    print(t, "diferencia máxima:", max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q)))
"""),
    codigo(UTIL),
    codigo("""
# Determinismo: dos corridas idénticas deben dar el MISMO archivo (el diseño no usa atómicas)
for k in (1, 2):
    !./nbody_cuda simular u20000.txt --pasos 20 --energia no --salida det{k}.txt > /dev/null
print("archivos idénticos:", filecmp.cmp("det1.txt", "det2.txt", shallow=False))
"""),
    md("## 4. Caso oficial: N = 20 000, 100 pasos (energía incluida) y speedup contra C en esta misma máquina"),
    codigo("""
r = subprocess.run(["./nbody_seq", "simular", "u20000.txt"], capture_output=True, text=True)
print(r.stdout)
T_cpu = float([l for l in r.stdout.splitlines() if l.startswith("RESUMEN")][0].split(",")[5])
of = [correr("./nbody_cuda", "u20000.txt", "--recorrido", rec, reps=3, etiqueta="oficial") for rec in ("hilo", "warp")]
tabla(of)
for f in of:
    print(f"speedup GPU ({f['recorrido']}) contra C secuencial: {T_cpu / f['total']:.1f}x")
"""),
    md("## 5. Desglose por fase según N"),
    codigo("""
fases = [correr("./nbody_cuda", f"u{n}.txt", "--pasos", 10, "--energia", "no", reps=3, etiqueta="N")
         for n in (20000, 50000, 100000, 200000)]
tabla(fases)
for f in fases:
    partes = {k: 100 * f[k] / f["total"] for k in ("ordenar", "construir", "masas", "recorrido_s", "integ")}
    print(f["N"], {k: f"{v:.0f}%" for k, v in partes.items()})
"""),
    md("""
## 6. Divergencia dentro del warp
`morton`: hilos vecinos calculan partículas vecinas. `aleatoria`: se rompe esa coherencia.
`warp`: los 32 hilos votan y recorren juntos. **Anote la predicción antes de ejecutar.**
"""),
    codigo("""
for datos in ("u100000.txt", "cumulos100k.txt", "concentrado100k.txt"):
    print("###", datos)
    tabla([correr("./nbody_cuda", datos, "--pasos", 5, "--energia", "no", "--recorrido", rec, "--asignacion", asig,
                  reps=3, etiqueta=datos) for rec in ("hilo", "warp") for asig in ("morton", "aleatoria")])
"""),
    md("## 7. Tamaño de bloque, precisión y θ"),
    codigo("""
tabla([correr("./nbody_cuda", "u100000.txt", "--pasos", 5, "--energia", "no", "--bloque", b, reps=3, etiqueta="bloque")
       for b in (32, 64, 128, 256, 512)])
print()
tabla([correr(e, "u20000.txt", "--pasos", 100, reps=1, etiqueta="precision") for e in ("./nbody_cuda", "./nbody_cuda_d")])
print()
tabla([correr("./nbody_cuda", "u100000.txt", "--pasos", 5, "--energia", "no", "--theta", th, reps=3, etiqueta=f"theta {th}")
       for th in (0.3, 0.5, 0.8)])
"""),
    md("""
## 8. Errores de memoria y de sincronización con `compute-sanitizer`
`memcheck`: accesos fuera de rango. `initcheck`: lecturas sin inicializar. `synccheck`: uso de barreras.
`racecheck` **solo analiza memoria compartida del bloque**; este código no la usa, así que que no reporte
nada **no demuestra** que no haya carreras en memoria global. Para eso: diseño (cada hilo escribe solo
su posición o un tramo propio) y la prueba de determinismo de la sección 3.
"""),
    codigo("""
!nvcc -O1 -lineinfo -std=c++17 -o nbody_san nbody_cuda.cu
for herramienta in ["memcheck", "racecheck", "initcheck", "synccheck"]:
    for rec in ["hilo", "warp"]:
        print(f"=============== {herramienta} / {rec}")
        !compute-sanitizer --tool {herramienta} ./nbody_san simular duplicados_3k.txt --pasos 2 --energia no --recorrido {rec} 2>&1 | tail -15
"""),
    md("## 9. Guardar resultados"),
    codigo("""
with open("resultados_cuda.csv", "w", newline="") as f:
    claves = ["etiqueta", "N", "theta", "pasos", "recorrido", "asignacion", "bloque", "precision", "reps",
              "total", "total_min", "total_max", "ordenar", "construir", "masas", "recorrido_s", "integ", "deriva"]
    w = csv.DictWriter(f, fieldnames=claves, extrasaction="ignore")
    w.writeheader(); w.writerows(TODO)
from google.colab import files
files.download("resultados_cuda.csv")
"""),
    md("""
## Qué anotar para la sustentación
1. Qué fase domina y cómo cambia con N.
2. Efecto de `morton` frente a `aleatoria` (divergencia y caché) y de `hilo` frente a `warp`.
3. `float` frente a `double`: tiempo y deriva de energía.
4. Con qué N la GPU gana a la CPU (con N pequeño pierde: costo de lanzar y copiar).
5. Guarde el notebook **con las salidas** (el enunciado pide la sesión ya probada).
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "cells": [dict(c, id=f"c{i:02d}") for i, c in enumerate(celdas)]}
salida = aqui / "nbody_cuda_colab.ipynb"
salida.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{salida.name}: {len(celdas)} celdas")
