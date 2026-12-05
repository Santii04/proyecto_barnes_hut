#!/usr/bin/env python3
"""
Generador de distribuciones de partículas para el proyecto N-cuerpos.

Formato de salida (el del enunciado): N filas, 7 columnas
    x  y  z  vx  vy  vz  m
sin encabezado. Solo usa la biblioteca estándar de Python.

Tipos
  uniforme     Lo que pide el enunciado: posiciones al azar en el cubo unitario,
               velocidades 0, masas 1/N.
  cumulos      K nubes gaussianas densas (desbalance de carga).
  concentrado  95 % de las partículas en un volumen diminuto + 5 % uniforme.
  colision     Dos cúmulos densos que se acercan entre sí.
  duplicados   Uniforme, pero 10 % de las partículas repiten EXACTAMENTE la
               posición de otra (prueba el límite de profundidad del árbol).

Ejemplos
  ../.venv-py/bin/python generar_datos.py uniforme 20000 -o ../datos/uniforme_20k.txt
  ../.venv-py/bin/python generar_datos.py cumulos 50000 --semilla 7 --k 8 -o ../datos/cumulos_50k.txt
"""
import argparse
import random
import sys


def uniforme(n, rng, **_):
    m = 1.0 / n
    return [(rng.random(), rng.random(), rng.random(), 0.0, 0.0, 0.0, m) for _ in range(n)]


def cumulos(n, rng, k=5, sigma=0.02, **_):
    m = 1.0 / n
    centros = [(rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)) for _ in range(k)]
    out = []
    for i in range(n):
        cx, cy, cz = centros[i % k]
        out.append((rng.gauss(cx, sigma), rng.gauss(cy, sigma), rng.gauss(cz, sigma), 0.0, 0.0, 0.0, m))
    return out


def concentrado(n, rng, **_):
    m = 1.0 / n
    out = []
    for _ in range(n):
        if rng.random() < 0.95:
            out.append((rng.gauss(0.5, 3e-4), rng.gauss(0.5, 3e-4), rng.gauss(0.5, 3e-4), 0.0, 0.0, 0.0, m))
        else:
            out.append((rng.random(), rng.random(), rng.random(), 0.0, 0.0, 0.0, m))
    return out


def colision(n, rng, sigma=0.03, v=0.5, **_):
    m = 1.0 / n
    out = []
    for i in range(n):
        lado = -1.0 if i % 2 == 0 else 1.0
        cx = 0.5 + 0.2 * lado
        out.append((rng.gauss(cx, sigma), rng.gauss(0.5, sigma), rng.gauss(0.5, sigma),
                    -lado * v, 0.0, 0.0, m))
    return out


def duplicados(n, rng, **_):
    out = uniforme(n, rng)
    for i in range(n // 10):
        j = rng.randrange(0, n - n // 10)
        k = n - 1 - i
        out[k] = (out[j][0], out[j][1], out[j][2], 0.0, 0.0, 0.0, 1.0 / n)
    return out


TIPOS = {"uniforme": uniforme, "cumulos": cumulos, "concentrado": concentrado,
         "colision": colision, "duplicados": duplicados}


def main():
    ap = argparse.ArgumentParser(description="Genera partículas (x y z vx vy vz m).")
    ap.add_argument("tipo", choices=TIPOS)
    ap.add_argument("n", type=int, help="número de partículas")
    ap.add_argument("--semilla", type=int, default=12345, help="semilla fija (reproducible)")
    ap.add_argument("--k", type=int, default=5, help="número de cúmulos (tipo cumulos)")
    ap.add_argument("-o", "--salida", default="-", help="archivo de salida (por defecto, pantalla)")
    a = ap.parse_args()
    if a.n < 2:
        sys.exit("n debe ser >= 2")

    rng = random.Random(a.semilla)
    filas = TIPOS[a.tipo](a.n, rng, k=a.k)
    f = sys.stdout if a.salida == "-" else open(a.salida, "w")
    for fila in filas:
        f.write(" ".join("%.17g" % v for v in fila) + "\n")
    if f is not sys.stdout:
        f.close()
        print(f"{a.salida}: {a.n} partículas, tipo={a.tipo}, semilla={a.semilla}", file=sys.stderr)


if __name__ == "__main__":
    main()
