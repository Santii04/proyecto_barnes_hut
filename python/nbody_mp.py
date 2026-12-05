#!/usr/bin/env python3
"""
N cuerpos con Barnes-Hut en Python (NumPy) y multiprocessing.

Cada paso:
  1. claves de Morton y ordenamiento de las partículas          (proceso principal)
  2. construcción del árbol por niveles, vectorizada            (proceso principal, salvo --arbol reconstruir)
  3. fuerzas: las partículas se reparten en trozos contiguos    (procesos trabajadores)
  4. leapfrog                                                   (proceso principal)

Tres formas de que los trabajadores conozcan el árbol (--arbol):
  compartido   arreglos planos en memoria compartida (RawArray): se escribe una vez, todos leen
  reconstruir  solo se comparten las partículas; CADA trabajador reconstruye el árbol
  pickle       comunicación explícita: árbol y partículas viajan serializados con cada tarea

--procesos 0 es la versión secuencial (sin multiprocessing): es el mejor secuencial en Python.

Uso:  python nbody_mp.py simular|verificar datos.txt [opciones]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # NumPy sin hilos propios: el paralelismo lo ponen los procesos

import argparse
import ctypes
import multiprocessing as mp
import sys
import time

import numpy as np

NIVELES = 21                                 # niveles de la clave de Morton (21 bits por eje)
CAMPOS_F = ("gx", "gy", "gz", "h", "m", "cx", "cy", "cz")
CAMPOS_I = ("hijo", "nhijos", "ini", "cuenta")


def ajustar_memoria():
    """El recorrido vectorizado crea y libera miles de arreglos temporales de cientos de KB. Con los
    umbrales por defecto de glibc, un proceso recién creado devuelve esas páginas al sistema y las
    vuelve a pedir (medido: 413 590 fallos de página contra 18 337, y los trabajadores ~1,45x más
    lentos que el secuencial). Se suben los umbrales para que la memoria se reutilice."""
    if os.environ.get("NBODY_SIN_AJUSTE"):
        return
    try:
        libc = ctypes.CDLL(None)
        libc.mallopt(-3, 128 * 1024 * 1024)      # M_MMAP_THRESHOLD
        libc.mallopt(-1, 128 * 1024 * 1024)      # M_TRIM_THRESHOLD
    except (OSError, AttributeError):
        pass                                     # sistema sin glibc: se sigue sin el ajuste


# ------------------------------------------------------------------ Morton
def separar3(q):
    """Separa los 21 bits de q dejando dos ceros entre cada bit (vectorizado)."""
    q = q & np.uint64(0x1FFFFF)
    for desplazamiento, mascara in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
                                    (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        q = (q | (q << np.uint64(desplazamiento))) & np.uint64(mascara)
    return q


def caja_de(x, y, z):
    """Cubo raíz con los mínimos y máximos reales (misma definición que en C)."""
    mn = np.array([x.min(), y.min(), z.min()])
    lado = max(x.max() - mn[0], y.max() - mn[1], z.max() - mn[2])
    return mn, lado * (1.0 + 1e-9) + 1e-12


def claves_morton(x, y, z, mn, cubo):
    esc = 2097152.0 / cubo if cubo > 0 else 0.0
    q = [np.clip((v - mn[k]) * esc, 0.0, 2097151.0).astype(np.uint64) for k, v in enumerate((x, y, z))]
    return separar3(q[0]) | (separar3(q[1]) << np.uint64(1)) | (separar3(q[2]) << np.uint64(2))


# ------------------------------------------------------------------ árbol
def construir_arbol(claves, x, y, z, m, mn, cubo):
    """Árbol por niveles a partir de partículas ORDENADAS por clave. Sin recursión ni bucle por partícula.

    Los nodos quedan numerados nivel por nivel, y los hijos de cada nodo son contiguos:
    hijo[n] .. hijo[n] + nhijos[n] - 1. Una hoja (nhijos = 0) cubre las partículas
    ini[n] .. ini[n] + cuenta[n] - 1.
    """
    n = len(claves)
    ini = np.zeros(1, np.int64)
    cuenta = np.array([n], np.int64)
    h = np.array([0.5 * cubo])
    g = [np.array([mn[k] + 0.5 * cubo]) for k in range(3)]
    niveles, base = [], 0
    for nivel in range(NIVELES + 1):
        total = len(ini)
        dividir = np.flatnonzero((cuenta > 1) & (nivel < NIVELES))
        hijo = np.zeros(total, np.int64)
        nhijos = np.zeros(total, np.int64)
        niveles.append(dict(gx=g[0], gy=g[1], gz=g[2], h=h, hijo=hijo, nhijos=nhijos, ini=ini, cuenta=cuenta))
        if len(dividir) == 0:
            break
        # todas las partículas de los nodos que se dividen, con el número de su padre
        c = cuenta[dividir]
        padre = np.repeat(np.arange(len(dividir)), c)
        part = np.repeat(ini[dividir] - (np.cumsum(c) - c), c) + np.arange(c.sum())
        octante = ((claves[part] >> np.uint64(3 * (NIVELES - 1 - nivel))) & np.uint64(7)).astype(np.int64)
        codigo = padre * 8 + octante                      # no decreciente porque las claves están ordenadas
        corte = np.flatnonzero(np.r_[True, codigo[1:] != codigo[:-1]])
        cod = codigo[corte]
        p_local, oc = cod // 8, cod % 8
        nh = np.bincount(p_local, minlength=len(dividir))
        nhijos[dividir] = nh
        siguiente = base + total
        hijo[dividir] = siguiente + np.cumsum(nh) - nh
        medio = 0.5 * h[dividir][p_local]
        g = [g[k][dividir][p_local] + np.where((oc >> k) & 1, medio, -medio) for k in range(3)]
        h = medio
        ini = part[corte]
        cuenta = np.diff(np.r_[corte, len(codigo)])
        base = siguiente
    _masas(niveles, x, y, z, m)
    return {k: np.concatenate([nv[k] for nv in niveles]) for k in CAMPOS_F + CAMPOS_I}


def _masas(niveles, x, y, z, m):
    """Masa y centro de masa de abajo hacia arriba, sumando los hijos en orden de octante (como en C)."""
    base = np.cumsum([0] + [len(nv["ini"]) for nv in niveles])
    for l in range(len(niveles) - 1, -1, -1):
        nv = niveles[l]
        total = len(nv["ini"])
        masa, sx, sy, sz = (np.zeros(total) for _ in range(4))
        hoja = nv["nhijos"] == 0
        uno = np.flatnonzero(hoja & (nv["cuenta"] == 1))
        i = nv["ini"][uno]
        masa[uno], sx[uno], sy[uno], sz[uno] = m[i], m[i] * x[i], m[i] * y[i], m[i] * z[i]
        for k in np.flatnonzero(hoja & (nv["cuenta"] > 1)):     # solo partículas casi coincidentes
            for j in range(nv["ini"][k], nv["ini"][k] + nv["cuenta"][k]):
                masa[k] += m[j]; sx[k] += m[j] * x[j]; sy[k] += m[j] * y[j]; sz[k] += m[j] * z[j]
        internos = np.flatnonzero(~hoja)
        if len(internos):
            h = niveles[l + 1]
            cortes = nv["hijo"][internos] - base[l + 1]         # bloques contiguos del nivel siguiente
            masa[internos] = np.add.reduceat(h["m"], cortes)
            sx[internos] = np.add.reduceat(h["m"] * h["cx"], cortes)
            sy[internos] = np.add.reduceat(h["m"] * h["cy"], cortes)
            sz[internos] = np.add.reduceat(h["m"] * h["cz"], cortes)
        div = np.where(masa > 0, masa, 1.0)
        nv["m"], nv["cx"], nv["cy"], nv["cz"] = masa, sx / div, sy / div, sz / div


# ------------------------------------------------------------------ fuerzas
def _acumular(ax, ay, az, local, dx, dy, dz, mj, eps2, nlote):
    r2 = dx * dx + dy * dy + dz * dz + eps2
    inv = 1.0 / np.sqrt(r2)
    f = mj * inv * inv * inv
    ax += np.bincount(local, weights=f * dx, minlength=nlote)
    ay += np.bincount(local, weights=f * dy, minlength=nlote)
    az += np.bincount(local, weights=f * dz, minlength=nlote)


def fuerzas_lote(t, x, y, z, m, a, b, theta, eps):
    """Aceleración de las partículas [a, b). En vez de recorrer el árbol partícula por partícula se
    mantiene un FRENTE de pares (partícula, nodo) que se evalúa todo a la vez con NumPy."""
    nlote = b - a
    ax, ay, az = np.zeros(nlote), np.zeros(nlote), np.zeros(nlote)
    p = np.arange(a, b)
    nd = np.zeros(nlote, np.int64)
    eps2, th2, visitas = eps * eps, theta * theta, 0
    while p.size:
        visitas += p.size
        es_hoja = t["nhijos"][nd] == 0
        # --- hojas: interacción directa con sus partículas (menos la propia)
        ph, nh = p[es_hoja], nd[es_hoja]
        if ph.size:
            c = t["cuenta"][nh]
            if c.max() > 1:
                ph = np.repeat(ph, c)
                j = np.repeat(t["ini"][nh] - (np.cumsum(c) - c), c) + np.arange(c.sum())
            else:
                j = t["ini"][nh]
            otro = j != ph
            ph, j = ph[otro], j[otro]
            _acumular(ax, ay, az, ph - a, x[j] - x[ph], y[j] - y[ph], z[j] - z[ph], m[j], eps2, nlote)
        # --- nodos internos: aceptar (masa puntual) o abrir
        p, nd = p[~es_hoja], nd[~es_hoja]
        if not p.size:
            break
        xi, yi, zi = x[p], y[p], z[p]
        h = t["h"][nd]
        dx, dy, dz = t["cx"][nd] - xi, t["cy"][nd] - yi, t["cz"][nd] - zi
        d2 = dx * dx + dy * dy + dz * dz
        contiene = (np.abs(xi - t["gx"][nd]) <= h) & (np.abs(yi - t["gy"][nd]) <= h) & (np.abs(zi - t["gz"][nd]) <= h)
        lado = 2.0 * h
        ok = ~contiene & (lado * lado < th2 * d2)
        if ok.any():
            _acumular(ax, ay, az, p[ok] - a, dx[ok], dy[ok], dz[ok], t["m"][nd[ok]], eps2, nlote)
        p, nd = p[~ok], nd[~ok]
        k = t["nhijos"][nd]
        p = np.repeat(p, k)
        nd = np.repeat(t["hijo"][nd] - (np.cumsum(k) - k), k) + np.arange(k.sum())
    return ax, ay, az, visitas


def fuerzas_rango(t, x, y, z, m, a, b, theta, eps, lote, ax, ay, az):
    """Procesa [a, b) en lotes (acota la memoria del frente) y escribe SOLO en ax[a:b], ay[a:b], az[a:b]."""
    visitas = 0
    for i in range(a, b, lote):
        j = min(i + lote, b)
        ax[i:j], ay[i:j], az[i:j], v = fuerzas_lote(t, x, y, z, m, i, j, theta, eps)
        visitas += v
    return visitas


def directas(x, y, z, m, a, b, eps, lote=256):
    """Referencia O(N^2) para las partículas [a, b)."""
    ax, ay, az = np.zeros(b - a), np.zeros(b - a), np.zeros(b - a)
    for i in range(a, b, lote):
        j = min(i + lote, b)
        dx, dy, dz = x[None, :] - x[i:j, None], y[None, :] - y[i:j, None], z[None, :] - z[i:j, None]
        inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz + eps * eps)
        f = m * inv * inv * inv
        f[np.arange(j - i), np.arange(i, j)] = 0.0
        ax[i - a:j - a], ay[i - a:j - a], az[i - a:j - a] = (f * dx).sum(1), (f * dy).sum(1), (f * dz).sum(1)
    return ax, ay, az


# ------------------------------------------------------------------ trabajadores
W = {}                                          # estado de cada proceso trabajador


def _vista(raw, tipo):
    return np.frombuffer(raw, dtype=tipo)


def iniciar_trabajador(raw_part, raw_acc, raw_f, raw_i, n, cap):
    """Se ejecuta UNA vez en cada trabajador: crea vistas NumPy sobre la memoria compartida (sin copiar)."""
    ajustar_memoria()
    W["part"] = _vista(raw_part, np.float64).reshape(4, n)
    W["acc"] = _vista(raw_acc, np.float64).reshape(3, n)
    f = _vista(raw_f, np.float64).reshape(len(CAMPOS_F), cap)
    i = _vista(raw_i, np.int64).reshape(len(CAMPOS_I), cap)
    W["arbol"] = {**{c: f[k] for k, c in enumerate(CAMPOS_F)}, **{c: i[k] for k, c in enumerate(CAMPOS_I)}}
    W["paso"] = -1


def tarea_fuerzas(arg):
    """Un trozo [a, b). Escribe sus aceleraciones en la memoria compartida (rangos disjuntos: sin Lock)."""
    modo, a, b, theta, eps, lote, extra = arg
    t0 = time.perf_counter()
    x, y, z, m = W["part"]
    construccion = 0.0
    if modo == "compartido":
        arbol = W["arbol"]
    elif modo == "reconstruir":
        paso, mn, cubo = extra
        if W["paso"] != paso:                   # una vez por paso en cada trabajador
            c0 = time.perf_counter()
            W["propio"] = construir_arbol(claves_morton(x, y, z, mn, cubo), x, y, z, m, mn, cubo)
            W["paso"] = paso
            construccion = time.perf_counter() - c0
        arbol = W["propio"]
    else:                                       # pickle: todo llegó serializado como argumento
        arbol, (x, y, z, m) = extra
    ax, ay, az = W["acc"]
    fuerzas_rango(arbol, x, y, z, m, a, b, theta, eps, lote, ax, ay, az)
    return os.getpid(), time.perf_counter() - t0, construccion


def tarea_energia(arg):
    """Energía de un rango (los resultados se suman en el principal: patrón de reducción)."""
    a, b, eps, vel2 = arg
    x, y, z, m = W["part"]
    k, u = 0.5 * float(np.sum(m[a:b] * vel2)), 0.0
    for i in range(a, b, 256):
        j = min(i + 256, b)
        dx, dy, dz = x[None, :] - x[i:j, None], y[None, :] - y[i:j, None], z[None, :] - z[i:j, None]
        p = m[i:j, None] * m[None, :] / np.sqrt(dx * dx + dy * dy + dz * dz + eps * eps)
        p[np.arange(j - i), np.arange(i, j)] = 0.0
        u -= 0.5 * float(p.sum())               # cada par se cuenta desde sus dos extremos
    return k + u


# ------------------------------------------------------------------ motor
class Motor:
    def __init__(self, datos, args):
        self.a = args
        self.n = n = len(datos)
        self.x, self.y, self.z, self.vx, self.vy, self.vz, self.m = (datos[:, k].copy() for k in range(7))
        self.id = np.arange(n)
        self.acc = np.zeros((3, n))
        self.t = dict.fromkeys(("ordenar", "arbol", "copiar", "fuerzas", "integ", "constr_trab"), 0.0)
        self.ocupado = {}
        self.paso = 0
        self.pool = None
        if args.procesos > 0:
            ctx = mp.get_context(args.inicio) if args.inicio else mp.get_context()
            self.cap = args.capacidad or 8 * n + 1024
            rp, ra = ctx.RawArray("d", 4 * n), ctx.RawArray("d", 3 * n)
            rf, ri = ctx.RawArray("d", len(CAMPOS_F) * self.cap), ctx.RawArray("q", len(CAMPOS_I) * self.cap)
            self.s_part = _vista(rp, np.float64).reshape(4, n)
            self.s_acc = _vista(ra, np.float64).reshape(3, n)
            self.s_f = _vista(rf, np.float64).reshape(len(CAMPOS_F), self.cap)
            self.s_i = _vista(ri, np.int64).reshape(len(CAMPOS_I), self.cap)
            t0 = time.perf_counter()
            # UN pool para toda la simulación: crear procesos es caro
            self.pool = ctx.Pool(args.procesos, iniciar_trabajador, (rp, ra, rf, ri, n, self.cap))
            self.pool.map(_nada, range(args.procesos))      # fuerza el arranque para medirlo
            self.t_pool = time.perf_counter() - t0

    def cerrar(self):
        if self.pool:
            self.pool.close()                   # close antes que join
            self.pool.join()
            self.pool = None

    def ordenar(self):
        mn, cubo = caja_de(self.x, self.y, self.z)
        k = claves_morton(self.x, self.y, self.z, mn, cubo)
        o = np.argsort(k, kind="stable")
        for nombre in ("x", "y", "z", "vx", "vy", "vz", "m", "id"):
            setattr(self, nombre, getattr(self, nombre)[o])
        return k[o], mn, cubo

    def trozos(self):
        total = max(1, self.a.procesos * self.a.trozos)
        cortes = np.linspace(0, self.n, total + 1).astype(int)
        return [(int(cortes[i]), int(cortes[i + 1])) for i in range(total) if cortes[i + 1] > cortes[i]]

    def fuerzas(self, theta=None):
        a = self.a
        theta = a.theta if theta is None else theta
        self.paso += 1
        t0 = time.perf_counter()
        claves, mn, cubo = self.ordenar()
        t1 = time.perf_counter()
        arbol = None
        if not self.pool or a.arbol != "reconstruir":
            arbol = construir_arbol(claves, self.x, self.y, self.z, self.m, mn, cubo)
        t2 = time.perf_counter()
        if not self.pool:
            self.acc = np.zeros((3, self.n))
            fuerzas_rango(arbol, self.x, self.y, self.z, self.m, 0, self.n, theta, a.eps, a.lote, *self.acc)
            t3 = t2
        else:
            self.s_part[:] = (self.x, self.y, self.z, self.m)
            extra = None
            if a.arbol == "compartido":
                nn = len(arbol["h"])
                if nn > self.cap:
                    raise SystemExit(f"el árbol tiene {nn} nodos y la capacidad es {self.cap}: use --capacidad")
                for k, c in enumerate(CAMPOS_F):
                    self.s_f[k, :nn] = arbol[c]
                for k, c in enumerate(CAMPOS_I):
                    self.s_i[k, :nn] = arbol[c]
            elif a.arbol == "reconstruir":
                extra = (self.paso, mn, cubo)
            else:
                extra = (arbol, (self.x, self.y, self.z, self.m))
            tareas = [(a.arbol, i, j, theta, a.eps, a.lote, extra) for i, j in self.trozos()]
            t3 = time.perf_counter()
            # chunksize=1: cada trabajador pide el siguiente trozo al terminar (reparto dinámico).
            # map espera a TODOS: es la barrera entre pasos.
            for pid, seg, cons in self.pool.map(tarea_fuerzas, tareas, chunksize=1):
                self.ocupado[pid] = self.ocupado.get(pid, 0.0) + seg
                self.t["constr_trab"] += cons
            self.acc = self.s_acc.copy()
        t4 = time.perf_counter()
        self.t["ordenar"] += t1 - t0
        self.t["arbol"] += t2 - t1
        self.t["copiar"] += t3 - t2
        self.t["fuerzas"] += t4 - t3

    def paso_leapfrog(self):
        dt = self.a.dt
        t0 = time.perf_counter()
        self.vx += 0.5 * dt * self.acc[0]; self.vy += 0.5 * dt * self.acc[1]; self.vz += 0.5 * dt * self.acc[2]
        self.x += dt * self.vx; self.y += dt * self.vy; self.z += dt * self.vz
        self.t["integ"] += time.perf_counter() - t0
        self.fuerzas()
        t0 = time.perf_counter()
        self.vx += 0.5 * dt * self.acc[0]; self.vy += 0.5 * dt * self.acc[1]; self.vz += 0.5 * dt * self.acc[2]
        self.t["integ"] += time.perf_counter() - t0

    def energia(self):
        vel2 = self.vx ** 2 + self.vy ** 2 + self.vz ** 2
        if self.pool:
            self.s_part[:] = (self.x, self.y, self.z, self.m)
            tareas = [(i, j, self.a.eps, vel2[i:j]) for i, j in self.trozos()]
            return sum(self.pool.map(tarea_energia, tareas, chunksize=1))
        W["part"] = np.array([self.x, self.y, self.z, self.m])
        return tarea_energia((0, self.n, self.a.eps, vel2))

    def guardar(self, ruta):
        o = np.argsort(self.id)                 # orden original del archivo
        np.savetxt(ruta, np.column_stack([v[o] for v in (self.x, self.y, self.z, self.vx, self.vy, self.vz, self.m)]),
                   fmt="%.17g")


def _nada(_):
    return None


# ------------------------------------------------------------------ programa
def verificar(motor):
    ok = True
    print(f"N={motor.n}  procesos={motor.a.procesos}  arbol={motor.a.arbol}  eps={motor.a.eps}")
    print(f"{'theta':>6} {'err_global':>12} {'err_max':>12}")
    for theta in (0.0, 0.3, 0.5, 0.8):
        motor.fuerzas(theta)
        ref = np.array(directas(motor.x, motor.y, motor.z, motor.m, 0, motor.n, motor.a.eps))
        d = np.sqrt(((motor.acc - ref) ** 2).sum(0))
        r = np.sqrt((ref ** 2).sum(0))
        err = np.sqrt((d ** 2).sum() / (r ** 2).sum())
        print(f"{theta:6.2f} {err:12.3e} {np.max(d[r > 0] / r[r > 0]):12.3e}")
        ok &= theta > 0 or err < 1e-9
    print("theta=0 coincide con la suma directa:", "SI" if ok else "NO  <-- hay un error")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Barnes-Hut con NumPy y multiprocessing")
    ap.add_argument("modo", choices=("simular", "verificar"))
    ap.add_argument("datos")
    ap.add_argument("--procesos", type=int, default=0, help="0 = secuencial (sin multiprocessing)")
    ap.add_argument("--arbol", choices=("compartido", "reconstruir", "pickle"), default="compartido")
    ap.add_argument("--trozos", type=int, default=16, help="trozos por proceso (reparto dinámico)")
    ap.add_argument("--lote", type=int, default=128, help="partículas por lote vectorizado")
    ap.add_argument("--inicio", choices=("fork", "spawn", "forkserver"), help="método de arranque de procesos")
    ap.add_argument("--capacidad", type=int, default=0, help="nodos máximos en memoria compartida (8N+1024)")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--dt", type=float, default=0.001)
    ap.add_argument("--pasos", type=int, default=100)
    ap.add_argument("--energia", choices=("si", "no", "auto"), default="auto")
    ap.add_argument("--salida")
    ap.add_argument("--sin-ajuste-memoria", action="store_true", help="no tocar los umbrales de malloc (para medir su efecto)")
    args = ap.parse_args()
    if args.sin_ajuste_memoria:
        os.environ["NBODY_SIN_AJUSTE"] = "1"          # los trabajadores lo heredan
    ajustar_memoria()
    if args.eps <= 0 or args.procesos < 0 or args.trozos < 1 or args.lote < 1:
        ap.error("eps > 0, procesos >= 0, trozos >= 1, lote >= 1")
    try:
        datos = np.loadtxt(args.datos, ndmin=2)
    except (OSError, ValueError) as e:
        sys.exit(f"no se pudo leer {args.datos}: {e}")
    if datos.shape[1] != 7 or len(datos) < 2:
        sys.exit(f"{args.datos}: se esperan al menos 2 filas de 7 columnas")

    motor = Motor(datos, args)
    try:
        if args.modo == "verificar":
            return 0 if verificar(motor) else 1
        calc_e = args.energia == "si" or (args.energia == "auto" and motor.n <= 30000)
        e0 = motor.energia() if calc_e else 0.0
        inicio = time.perf_counter()
        motor.fuerzas()
        for _ in range(args.pasos):
            motor.paso_leapfrog()
        total = time.perf_counter() - inicio
        e1 = motor.energia() if calc_e else 0.0
        deriva = abs((e1 - e0) / e0) if calc_e else 0.0
        ocup = list(motor.ocupado.values())
        desb = max(ocup) / (sum(ocup) / args.procesos) if ocup else 1.0
        t = motor.t
        print(f"modo=python N={motor.n} theta={args.theta} pasos={args.pasos} procesos={args.procesos} "
              f"arbol={args.arbol if args.procesos else '-'} trozos={args.trozos} lote={args.lote}")
        if motor.pool:
            print(f"crear el pool (una sola vez): {motor.t_pool:.3f} s")
        print(f"tiempo total      {total:9.3f} s")
        for clave, nombre in (("ordenar", "ordenar"), ("arbol", "construir arbol"), ("copiar", "preparar/copiar"),
                              ("fuerzas", "fuerzas"), ("integ", "integracion")):
            print(f"  {nombre:<16}{t[clave]:9.3f} s ({100 * t[clave] / total:4.1f} %)")
        if args.procesos:
            print(f"  desbalance entre procesos {desb:.3f}   construccion en trabajadores (suma) {t['constr_trab']:.3f} s")
        if calc_e:
            print(f"energia: E0={e0:.9e}  E1={e1:.9e}  deriva relativa={deriva:.3e}")
        print(f"RESUMEN,python,{motor.n},{args.theta},{args.pasos},{total:.6f},{t['ordenar']:.6f},{t['arbol']:.6f},"
              f"{t['copiar']:.6f},{t['fuerzas']:.6f},{t['integ']:.6f},{deriva:.3e},{args.procesos},"
              f"{args.arbol},{desb:.4f},{t['constr_trab']:.6f}")
        if args.salida:
            motor.guardar(args.salida)
        return 0
    finally:
        motor.cerrar()


if __name__ == "__main__":                       # obligatorio: forkserver/spawn vuelven a importar el módulo
    sys.exit(main())
