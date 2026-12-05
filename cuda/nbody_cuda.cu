/*
 * nbody_cuda.cu - N cuerpos con Barnes-Hut en GPU (CUDA). Pensado para Colab (T4).
 *
 * Todo el paso ocurre en la GPU:
 *   ordenar    caja (thrust::minmax), claves de Morton, thrust::stable_sort_by_key y permutación
 *   construir  árbol APLANADO nivel por nivel: un kernel cuenta los hijos de cada nodo del nivel,
 *              thrust::exclusive_scan reparte posiciones y otro kernel los crea (sin atómicos)
 *   masas      de abajo hacia arriba, un kernel por nivel (el fin de cada kernel es la barrera)
 *   recorrido  sin recursión, con pila explícita; --recorrido hilo | warp
 *   integrar   leapfrog
 * Los tiempos se miden con cudaEvent por fase (Colab no tiene nsys/ncu).
 *
 * Compilar:  nvcc -O3 -std=c++17 -o nbody_cuda nbody_cuda.cu          (float)
 *            nvcc -O3 -std=c++17 -DDOBLE -o nbody_cuda_d nbody_cuda.cu (double)
 * Uso:       ./nbody_cuda simular|verificar datos.txt [opciones]
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <random>
#include <vector>

#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#ifndef LANZAR   /* la emulación en CPU define su propia versión */
#define LANZAR(kernel, bloques, hilos, ...) kernel<<<bloques, hilos>>>(__VA_ARGS__)
#endif

#ifdef DOBLE
typedef double real;
#else
typedef float real;
#endif

#define NIVELES 21                       /* niveles de la clave de Morton */
#define PILA_MAX (8 * (NIVELES + 3))
#define HD __host__ __device__

/* Estructuras de arreglos (SoA): lecturas coalescidas y sin punteros entre nodos. */
struct Parts { real *x, *y, *z, *vx, *vy, *vz, *m; int *id; };
struct Arbol {
    real *gx, *gy, *gz, *h, *m, *cx, *cy, *cz;
    uint64_t *pref;                      /* primera clave de la celda */
    int *nivel, *hijo, *nhijos, *ini, *cuenta;   /* hijos contiguos: hijo .. hijo+nhijos-1 */
};
struct Caja { double mnx, mny, mnz, cubo; };

/* --------------------------------------------------- funciones comunes */

HD inline uint64_t separar3(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8)  & 0x100f00f00f00f00fULL;
    x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;
    return x;
}

HD inline uint64_t cuantizar(double v, double mn, double esc) {
    double u = (v - mn) * esc;
    return u <= 0 ? 0 : (u >= 2097151.0 ? 2097151ULL : (uint64_t)u);
}

/* Límites de los 8 octantes dentro de [lo,hi): las claves están ordenadas -> búsqueda binaria. */
HD inline void limites(const uint64_t *clave, int lo, int hi, int nivel, int *lim) {
    int sh = 3 * (NIVELES - 1 - nivel);
    lim[0] = lo; lim[8] = hi;
    for (int o = 1; o < 8; o++) {
        int a = lim[o - 1], b = hi;
        while (a < b) { int m = a + (b - a) / 2; if (((clave[m] >> sh) & 7) >= (uint64_t)o) b = m; else a = m + 1; }
        lim[o] = a;
    }
}

/* ¿La celda contiene a la partícula? Se decide con ENTEROS (prefijo de la clave): en float, comparar
 * contra el centro geométrico podría fallar por redondeo y la partícula se atraería a sí misma. */
HD inline bool contiene(uint64_t clave, uint64_t pref, int nivel) {
    return nivel == 0 || ((clave ^ pref) >> (3 * (NIVELES - nivel))) == 0;
}

HD inline void interaccion(real dx, real dy, real dz, real mj, real eps2, real &ax, real &ay, real &az) {
    real r2 = dx * dx + dy * dy + dz * dz + eps2;
    real inv = (real)1 / sqrt(r2);
    real f = mj * inv * inv * inv;
    ax += f * dx; ay += f * dy; az += f * dz;
}

HD inline void sumar_hoja(const Arbol &a, const Parts &p, int nd, int i, real xi, real yi, real zi, real eps2,
                          real &ax, real &ay, real &az) {
    for (int j = a.ini[nd], fin = j + a.cuenta[nd]; j < fin; j++)
        if (j != i) interaccion(p.x[j] - xi, p.y[j] - yi, p.z[j] - zi, p.m[j], eps2, ax, ay, az);
}

/* ¿Hay que abrir la celda? Se abre si contiene a la partícula o si no cumple s/d < theta. */
HD inline bool abrir(const Arbol &a, int nd, uint64_t ki, real xi, real yi, real zi, real th2,
                     real &dx, real &dy, real &dz) {
    dx = a.cx[nd] - xi; dy = a.cy[nd] - yi; dz = a.cz[nd] - zi;
    real d2 = dx * dx + dy * dy + dz * dz, lado = 2 * a.h[nd];
    return contiene(ki, a.pref[nd], a.nivel[nd]) || !(lado * lado < th2 * d2);
}

/* ------------------------------------------------------------- kernels */

__global__ void k_claves(int n, Parts p, Caja c, uint64_t *clave, int *idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;                                      /* guarda de límites */
    double esc = c.cubo > 0 ? 2097152.0 / c.cubo : 0.0;
    clave[i] = separar3(cuantizar(p.x[i], c.mnx, esc)) | (separar3(cuantizar(p.y[i], c.mny, esc)) << 1) |
               (separar3(cuantizar(p.z[i], c.mnz, esc)) << 2);
    idx[i] = i;
}

__global__ void k_permutar(int n, Parts o, Parts d, const int *idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = idx[i];
    d.x[i] = o.x[j]; d.y[i] = o.y[j]; d.z[i] = o.z[j]; d.vx[i] = o.vx[j]; d.vy[i] = o.vy[j]; d.vz[i] = o.vz[j];
    d.m[i] = o.m[j]; d.id[i] = o.id[j];
}

__global__ void k_raiz(int n, Arbol a, Caja c) {
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;
    real h = (real)(0.5 * c.cubo);
    a.gx[0] = (real)(c.mnx + 0.5 * c.cubo); a.gy[0] = (real)(c.mny + 0.5 * c.cubo); a.gz[0] = (real)(c.mnz + 0.5 * c.cubo);
    a.h[0] = h; a.pref[0] = 0; a.nivel[0] = 0; a.ini[0] = 0; a.cuenta[0] = n; a.hijo[0] = 0; a.nhijos[0] = 0;
}

/* Paso 1 de cada nivel: cuántos hijos tendrá cada nodo del frente. */
__global__ void k_contar(int primero, int n, Arbol a, const uint64_t *clave, int *nuevos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int nd = primero + i, nh = 0;
    if (a.cuenta[nd] > 1 && a.nivel[nd] < NIVELES) {
        int lim[9];
        limites(clave, a.ini[nd], a.ini[nd] + a.cuenta[nd], a.nivel[nd], lim);
        for (int o = 0; o < 8; o++) nh += lim[o + 1] > lim[o];
    }
    a.nhijos[nd] = nh;
    nuevos[i] = nh;
}

/* Paso 2: con la suma prefija, cada nodo escribe a sus hijos en un tramo PROPIO (sin carreras). */
__global__ void k_crear(int primero, int n, int base, Arbol a, const uint64_t *clave, const int *despl) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int nd = primero + i;
    if (a.nhijos[nd] == 0) return;
    int lim[9], nivel = a.nivel[nd], c = base + despl[i];
    limites(clave, a.ini[nd], a.ini[nd] + a.cuenta[nd], nivel, lim);
    a.hijo[nd] = c;
    real q = a.h[nd] * (real)0.5;
    for (int o = 0; o < 8; o++) {
        if (lim[o + 1] == lim[o]) continue;
        a.gx[c] = a.gx[nd] + ((o & 1) ? q : -q); a.gy[c] = a.gy[nd] + ((o & 2) ? q : -q); a.gz[c] = a.gz[nd] + ((o & 4) ? q : -q);
        a.h[c] = q; a.nivel[c] = nivel + 1;
        a.pref[c] = a.pref[nd] | ((uint64_t)o << (3 * (NIVELES - 1 - nivel)));
        a.ini[c] = lim[o]; a.cuenta[c] = lim[o + 1] - lim[o]; a.hijo[c] = 0; a.nhijos[c] = 0;
        c++;
    }
}

/* Masa y centro de masa de los nodos de UN nivel (sus hijos ya están listos). */
__global__ void k_masas(int primero, int n, Arbol a, Parts p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int nd = primero + i;
    real m = 0, cx = 0, cy = 0, cz = 0;
    if (a.nhijos[nd] == 0) {
        for (int j = a.ini[nd], fin = j + a.cuenta[nd]; j < fin; j++) { m += p.m[j]; cx += p.m[j] * p.x[j]; cy += p.m[j] * p.y[j]; cz += p.m[j] * p.z[j]; }
    } else {
        for (int c = a.hijo[nd], fin = c + a.nhijos[nd]; c < fin; c++) { m += a.m[c]; cx += a.m[c] * a.cx[c]; cy += a.m[c] * a.cy[c]; cz += a.m[c] * a.cz[c]; }
    }
    a.m[nd] = m;
    a.cx[nd] = m > 0 ? cx / m : 0; a.cy[nd] = m > 0 ? cy / m : 0; a.cz[nd] = m > 0 ? cz / m : 0;
}

/* Recorrido A: cada hilo decide por su cuenta. Hilos vecinos tienen partículas vecinas (orden de
 * Morton), así que recorren caminos parecidos, pero pueden divergir dentro del warp. */
__global__ void k_fuerzas_hilo(int n, Arbol a, Parts p, const uint64_t *clave, const int *asig, real th2, real eps2,
                               real *ax, real *ay, real *az) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n) return;
    int i = asig ? asig[h] : h;       /* qué partícula calcula este hilo (por defecto, la h-ésima en orden de Morton) */
    real xi = p.x[i], yi = p.y[i], zi = p.z[i], fx = 0, fy = 0, fz = 0;
    int pila[PILA_MAX], sp = 0;
    pila[sp++] = 0;
    while (sp > 0) {
        int nd = pila[--sp];
        if (a.nhijos[nd] == 0) { sumar_hoja(a, p, nd, i, xi, yi, zi, eps2, fx, fy, fz); continue; }
        real dx, dy, dz;
        if (abrir(a, nd, clave[i], xi, yi, zi, th2, dx, dy, dz)) {
            for (int k = 0; k < a.nhijos[nd]; k++) pila[sp++] = a.hijo[nd] + k;
        } else interaccion(dx, dy, dz, a.m[nd], eps2, fx, fy, fz);
    }
    ax[i] = fx; ay[i] = fy; az[i] = fz;
}

/* Recorrido B: el warp (32 hilos) vota: si ALGUNO necesita abrir, abren todos. Todos siguen el mismo
 * camino (sin divergencia en la decisión); algunos hacen trabajo de más y ganan precisión.
 * Requiere blockDim múltiplo de 32. Los hilos sobrantes (i >= n) también recorren y votan "no". */
__global__ void k_fuerzas_warp(int n, Arbol a, Parts p, const uint64_t *clave, const int *asig, real th2, real eps2,
                               real *ax, real *ay, real *az) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    bool valido = h < n;
    int i = !valido ? 0 : (asig ? asig[h] : h);
    real xi = valido ? p.x[i] : 0, yi = valido ? p.y[i] : 0, zi = valido ? p.z[i] : 0, fx = 0, fy = 0, fz = 0;
    uint64_t ki = valido ? clave[i] : 0;
    int pila[PILA_MAX], sp = 0;
    pila[sp++] = 0;
    while (sp > 0) {
        int nd = pila[--sp];
        if (a.nhijos[nd] == 0) { if (valido) sumar_hoja(a, p, nd, i, xi, yi, zi, eps2, fx, fy, fz); continue; }
        real dx = 0, dy = 0, dz = 0;
        bool yo = valido && abrir(a, nd, ki, xi, yi, zi, th2, dx, dy, dz);
        if (__any_sync(0xffffffffu, yo)) {
            for (int k = 0; k < a.nhijos[nd]; k++) pila[sp++] = a.hijo[nd] + k;
        } else if (valido) interaccion(dx, dy, dz, a.m[nd], eps2, fx, fy, fz);
    }
    if (valido) { ax[i] = fx; ay[i] = fy; az[i] = fz; }
}

__global__ void k_directas(int n, Parts p, real eps2, real *ax, real *ay, real *az) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    real fx = 0, fy = 0, fz = 0;
    for (int j = 0; j < n; j++)
        if (j != i) interaccion(p.x[j] - p.x[i], p.y[j] - p.y[i], p.z[j] - p.z[i], p.m[j], eps2, fx, fy, fz);
    ax[i] = fx; ay[i] = fy; az[i] = fz;
}

__global__ void k_kick(int n, Parts p, const real *ax, const real *ay, const real *az, real dt2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p.vx[i] += dt2 * ax[i]; p.vy[i] += dt2 * ay[i]; p.vz[i] += dt2 * az[i];
}
__global__ void k_drift(int n, Parts p, real dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p.x[i] += dt * p.vx[i]; p.y[i] += dt * p.vy[i]; p.z[i] += dt * p.vz[i];
}

/* Energía por partícula en doble precisión; la suma total es una REDUCCIÓN (thrust::reduce):
 * así no hay un acumulador compartido (que sería una condición de carrera). */
__global__ void k_energia(int n, Parts p, double eps2, double *e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u = 0;
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        double dx = (double)p.x[j] - p.x[i], dy = (double)p.y[j] - p.y[i], dz = (double)p.z[j] - p.z[i];
        u -= (double)p.m[i] * p.m[j] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
    }
    e[i] = 0.5 * p.m[i] * ((double)p.vx[i] * p.vx[i] + (double)p.vy[i] * p.vy[i] + (double)p.vz[i] * p.vz[i]) + 0.5 * u;
}

/* ---------------------------------------------------------------- host */

#define REVISAR(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) { \
    fprintf(stderr, "error CUDA en %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); exit(1); } } while (0)

template <class T> static T *en_gpu(size_t n) { T *p = NULL; REVISAR(cudaMalloc((void **)&p, (n ? n : 1) * sizeof(T))); return p; }
template <class T> static thrust::device_ptr<T> dp(T *p) { return thrust::device_pointer_cast(p); }

struct Tiempos { double ordenar, construir, masas, fuerzas, integ; };

struct Sim {
    int n, cap, bloque, warp;
    int *asig;                           /* NULL = hilo h calcula la partícula h (orden de Morton) */
    Parts p, q;                          /* partículas y buffer doble para permutar */
    Arbol a;
    uint64_t *clave;
    int *idx, *nuevos, *despl;
    real *ax, *ay, *az;
    std::vector<int> nivel_ini;          /* primer nodo de cada nivel + centinela */
    cudaEvent_t e0, e1;
    Tiempos t;
    int nodos;
};

static int bloques(int n, int b) { return (n + b - 1) / b; }

/* Mide una fase con cudaEvent. Los kernels son ASÍNCRONOS: sin sincronizar el evento se mediría
 * solo el lanzamiento. */
template <class F> static void medir(Sim &s, double &acumulado, F fase) {
    REVISAR(cudaEventRecord(s.e0));
    fase();
    REVISAR(cudaEventRecord(s.e1));
    REVISAR(cudaEventSynchronize(s.e1));
    float ms = 0;
    REVISAR(cudaEventElapsedTime(&ms, s.e0, s.e1));
    acumulado += ms / 1000.0;
    REVISAR(cudaGetLastError());
}

static void ordenar(Sim &s, Caja &c) {
    real *ejes[3] = {s.p.x, s.p.y, s.p.z};
    double mn[3], mx[3];
    for (int k = 0; k < 3; k++) {
        auto mm = thrust::minmax_element(dp(ejes[k]), dp(ejes[k]) + s.n);
        mn[k] = (real)*mm.first; mx[k] = (real)*mm.second;
    }
    double lado = fmax(mx[0] - mn[0], fmax(mx[1] - mn[1], mx[2] - mn[2]));
    c.mnx = mn[0]; c.mny = mn[1]; c.mnz = mn[2]; c.cubo = lado * (1.0 + 1e-9) + 1e-12;
    LANZAR(k_claves, bloques(s.n, s.bloque), s.bloque, s.n, s.p, c, s.clave, s.idx);
    thrust::stable_sort_by_key(dp(s.clave), dp(s.clave) + s.n, dp(s.idx));
    LANZAR(k_permutar, bloques(s.n, s.bloque), s.bloque, s.n, s.p, s.q, s.idx);
    Parts t = s.p; s.p = s.q; s.q = t;
}

static void construir(Sim &s, const Caja &c) {
    LANZAR(k_raiz, 1, s.bloque, s.n, s.a, c);
    s.nivel_ini.assign(1, 0);
    int primero = 0, frente = 1, total = 1;
    while (frente > 0) {
        LANZAR(k_contar, bloques(frente, s.bloque), s.bloque, primero, frente, s.a, s.clave, s.nuevos);
        thrust::exclusive_scan(dp(s.nuevos), dp(s.nuevos) + frente, dp(s.despl));
        int ult_d = 0, ult_n = 0;
        REVISAR(cudaMemcpy(&ult_d, s.despl + frente - 1, sizeof(int), cudaMemcpyDeviceToHost));
        REVISAR(cudaMemcpy(&ult_n, s.nuevos + frente - 1, sizeof(int), cudaMemcpyDeviceToHost));
        int creados = ult_d + ult_n;
        if (creados == 0) break;
        if (total + creados > s.cap) { fprintf(stderr, "el arbol supera la capacidad (%d nodos): use --capacidad\n", s.cap); exit(1); }
        LANZAR(k_crear, bloques(frente, s.bloque), s.bloque, primero, frente, total, s.a, s.clave, s.despl);
        primero = total; frente = creados; total += creados;
        s.nivel_ini.push_back(primero);
    }
    s.nivel_ini.push_back(total);
    s.nodos = total;
}

static void masas(Sim &s) {
    for (int l = (int)s.nivel_ini.size() - 2; l >= 0; l--) {
        int primero = s.nivel_ini[l], cuantos = s.nivel_ini[l + 1] - primero;
        if (cuantos > 0) LANZAR(k_masas, bloques(cuantos, s.bloque), s.bloque, primero, cuantos, s.a, s.p);
    }
}

static void evaluar(Sim &s, double theta, double eps) {
    Caja c;
    medir(s, s.t.ordenar, [&] { ordenar(s, c); });
    medir(s, s.t.construir, [&] { construir(s, c); });
    medir(s, s.t.masas, [&] { masas(s); });
    medir(s, s.t.fuerzas, [&] {
        real th2 = (real)(theta * theta), eps2 = (real)(eps * eps);
        if (s.warp) LANZAR(k_fuerzas_warp, bloques(s.n, s.bloque), s.bloque, s.n, s.a, s.p, s.clave, s.asig, th2, eps2, s.ax, s.ay, s.az);
        else LANZAR(k_fuerzas_hilo, bloques(s.n, s.bloque), s.bloque, s.n, s.a, s.p, s.clave, s.asig, th2, eps2, s.ax, s.ay, s.az);
    });
}

static double energia(Sim &s, double eps) {
    double *e = en_gpu<double>(s.n);
    LANZAR(k_energia, bloques(s.n, s.bloque), s.bloque, s.n, s.p, eps * eps, e);
    REVISAR(cudaGetLastError());
    double total = thrust::reduce(dp(e), dp(e) + s.n, 0.0);
    REVISAR(cudaFree(e));
    return total;
}

static Parts nuevas_parts(int n) {
    Parts p = {en_gpu<real>(n), en_gpu<real>(n), en_gpu<real>(n), en_gpu<real>(n), en_gpu<real>(n), en_gpu<real>(n), en_gpu<real>(n), en_gpu<int>(n)};
    return p;
}

template <class T> static void subir(T *d, const std::vector<T> &h) { REVISAR(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T> static std::vector<T> bajar(const T *d, int n) { std::vector<T> h(n); REVISAR(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

static bool cargar(const char *ruta, Sim &s, int capacidad) {
    FILE *f = fopen(ruta, "r");
    if (!f) { perror(ruta); return false; }
    std::vector<real> v[7];
    char linea[512];
    while (fgets(linea, sizeof linea, f)) {
        const char *c = linea;
        while (*c == ' ' || *c == '\t') c++;
        if (*c == '\n' || *c == '\0' || *c == '#') continue;
        double d[7];
        if (sscanf(linea, "%lf %lf %lf %lf %lf %lf %lf", &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6]) != 7) {
            fprintf(stderr, "%s: fila %zu no tiene 7 columnas\n", ruta, v[0].size() + 1); fclose(f); return false;
        }
        for (int k = 0; k < 7; k++) v[k].push_back((real)d[k]);
    }
    fclose(f);
    int n = (int)v[0].size();
    if (n < 2) { fprintf(stderr, "se necesitan al menos 2 particulas\n"); return false; }
    s.n = n; s.cap = capacidad > 0 ? capacidad : 8 * n + 1024;
    s.p = nuevas_parts(n); s.q = nuevas_parts(n);
    real *dst[7] = {s.p.x, s.p.y, s.p.z, s.p.vx, s.p.vy, s.p.vz, s.p.m};
    for (int k = 0; k < 7; k++) subir(dst[k], v[k]);
    std::vector<int> id(n);
    for (int i = 0; i < n; i++) id[i] = i;
    subir(s.p.id, id);
    int cap = s.cap;
    Arbol a = {en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap), en_gpu<real>(cap),
               en_gpu<uint64_t>(cap), en_gpu<int>(cap), en_gpu<int>(cap), en_gpu<int>(cap), en_gpu<int>(cap), en_gpu<int>(cap)};
    s.a = a;
    s.clave = en_gpu<uint64_t>(n); s.idx = en_gpu<int>(n); s.nuevos = en_gpu<int>(cap); s.despl = en_gpu<int>(cap);
    s.ax = en_gpu<real>(n); s.ay = en_gpu<real>(n); s.az = en_gpu<real>(n);
    REVISAR(cudaEventCreate(&s.e0)); REVISAR(cudaEventCreate(&s.e1));
    s.t = Tiempos();
    return true;
}

/* Asignación ALEATORIA hilo -> partícula (semilla fija): destruye la coherencia dentro del warp.
 * Sirve para medir cuánto aporta el orden de Morton contra la divergencia. Los resultados no cambian. */
static void asignacion_aleatoria(Sim &s) {
    std::vector<int> v(s.n);
    for (int i = 0; i < s.n; i++) v[i] = i;
    std::mt19937 g(12345);
    std::shuffle(v.begin(), v.end(), g);
    s.asig = en_gpu<int>(s.n);
    subir(s.asig, v);
}

static void guardar(const char *ruta, const Sim &s) {
    const real *src[7] = {s.p.x, s.p.y, s.p.z, s.p.vx, s.p.vy, s.p.vz, s.p.m};
    std::vector<real> v[7];
    for (int k = 0; k < 7; k++) v[k] = bajar(src[k], s.n);
    std::vector<int> id = bajar(s.p.id, s.n), pos(s.n);
    for (int i = 0; i < s.n; i++) pos[id[i]] = i;
    FILE *f = fopen(ruta, "w");
    if (!f) { perror(ruta); return; }
    for (int o = 0; o < s.n; o++) {
        int i = pos[o];
        for (int k = 0; k < 7; k++) fprintf(f, "%.17g%c", (double)v[k][i], k == 6 ? '\n' : ' ');
    }
    fclose(f);
}

static int verificar(Sim &s, double eps) {
    const double thetas[] = {0.0, 0.3, 0.5, 0.8};
    double tol = sizeof(real) == 8 ? 1e-9 : 1e-4;
    int ok = 1;
    real *rx = en_gpu<real>(s.n), *ry = en_gpu<real>(s.n), *rz = en_gpu<real>(s.n);
    printf("N=%d precision=%s recorrido=%s bloque=%d\n%6s %12s %12s %8s\n", s.n, sizeof(real) == 8 ? "double" : "float",
           s.warp ? "warp" : "hilo", s.bloque, "theta", "err_global", "err_max", "nodos");
    for (int k = 0; k < 4; k++) {
        evaluar(s, thetas[k], eps);
        LANZAR(k_directas, bloques(s.n, s.bloque), s.bloque, s.n, s.p, (real)(eps * eps), rx, ry, rz);   /* mismas partículas, ya ordenadas */
        REVISAR(cudaDeviceSynchronize());
        std::vector<real> ax = bajar(s.ax, s.n), ay = bajar(s.ay, s.n), az = bajar(s.az, s.n), bx = bajar(rx, s.n), by = bajar(ry, s.n), bz = bajar(rz, s.n);
        double num = 0, den = 0, mx = 0;
        for (int i = 0; i < s.n; i++) {
            double d2 = pow((double)ax[i] - bx[i], 2) + pow((double)ay[i] - by[i], 2) + pow((double)az[i] - bz[i], 2);
            double r2 = (double)bx[i] * bx[i] + (double)by[i] * by[i] + (double)bz[i] * bz[i];
            num += d2; den += r2;
            if (r2 > 0 && sqrt(d2 / r2) > mx) mx = sqrt(d2 / r2);
        }
        double err = den > 0 ? sqrt(num / den) : 0;
        printf("%6.2f %12.3e %12.3e %8d\n", thetas[k], err, mx, s.nodos);
        if (thetas[k] == 0.0 && !(err < tol)) ok = 0;
    }
    printf("theta=0 coincide con la suma directa (tolerancia %.0e): %s\n", tol, ok ? "SI" : "NO  <-- hay un error");
    return ok;
}

static void uso(void) {
    fprintf(stderr, "Uso: nbody_cuda simular|verificar datos.txt [--theta 0.5] [--eps 0.05] [--dt 0.001] [--pasos 100]\n"
                    "       [--recorrido hilo|warp] [--asignacion morton|aleatoria] [--bloque 128] [--salida F]\n"
                    "       [--energia si|no|auto] [--capacidad NODOS]\n");
}

int main(int argc, char **argv) {
    if (argc < 3) { uso(); return 2; }
    double theta = 0.5, eps = 0.05, dt = 0.001;
    int pasos = 100, bloque = 128, warp = 0, capacidad = 0, aleatoria = 0;
    const char *salida = NULL, *en = "auto";
    for (int a = 3; a < argc; a += 2) {
        if (a + 1 >= argc) { uso(); return 2; }
        const char *o = argv[a], *w = argv[a + 1];
        if (!strcmp(o, "--theta")) theta = atof(w);
        else if (!strcmp(o, "--eps")) eps = atof(w);
        else if (!strcmp(o, "--dt")) dt = atof(w);
        else if (!strcmp(o, "--pasos")) pasos = atoi(w);
        else if (!strcmp(o, "--salida")) salida = w;
        else if (!strcmp(o, "--energia")) en = w;
        else if (!strcmp(o, "--bloque")) bloque = atoi(w);
        else if (!strcmp(o, "--capacidad")) capacidad = atoi(w);
        else if (!strcmp(o, "--recorrido") && (!strcmp(w, "hilo") || !strcmp(w, "warp"))) warp = !strcmp(w, "warp");
        else if (!strcmp(o, "--asignacion") && (!strcmp(w, "morton") || !strcmp(w, "aleatoria"))) aleatoria = !strcmp(w, "aleatoria");
        else { uso(); return 2; }
    }
    if (eps <= 0 || bloque < 1 || bloque > 1024) { fprintf(stderr, "eps > 0 y 1 <= bloque <= 1024\n"); return 2; }
    if (warp && bloque % 32) { fprintf(stderr, "--recorrido warp necesita --bloque multiplo de 32\n"); return 2; }
    if (strcmp(argv[1], "simular") && strcmp(argv[1], "verificar")) { uso(); return 2; }

    Sim s;
    s.bloque = bloque; s.warp = warp; s.asig = NULL;
    if (!cargar(argv[2], s, capacidad)) return 1;
    if (aleatoria) asignacion_aleatoria(s);
    if (!strcmp(argv[1], "verificar")) return verificar(s, eps) ? 0 : 1;

    int calc_e = !strcmp(en, "si") || (!strcmp(en, "auto") && s.n <= 50000);
    double E0 = calc_e ? energia(s, eps) : 0;
    s.t = Tiempos();
    cudaEvent_t ini, fin;
    REVISAR(cudaEventCreate(&ini)); REVISAR(cudaEventCreate(&fin));
    REVISAR(cudaEventRecord(ini));
    evaluar(s, theta, eps);
    for (int i = 0; i < pasos; i++) {
        medir(s, s.t.integ, [&] {
            LANZAR(k_kick, bloques(s.n, s.bloque), s.bloque, s.n, s.p, s.ax, s.ay, s.az, (real)(0.5 * dt));
            LANZAR(k_drift, bloques(s.n, s.bloque), s.bloque, s.n, s.p, (real)dt);
        });
        evaluar(s, theta, eps);
        medir(s, s.t.integ, [&] { LANZAR(k_kick, bloques(s.n, s.bloque), s.bloque, s.n, s.p, s.ax, s.ay, s.az, (real)(0.5 * dt)); });
    }
    REVISAR(cudaEventRecord(fin));
    REVISAR(cudaEventSynchronize(fin));
    float ms = 0;
    REVISAR(cudaEventElapsedTime(&ms, ini, fin));
    double total = ms / 1000.0, E1 = calc_e ? energia(s, eps) : 0, deriva = calc_e ? fabs((E1 - E0) / E0) : 0;
    const Tiempos &t = s.t;
    printf("modo=cuda N=%d theta=%g pasos=%d precision=%s recorrido=%s asignacion=%s bloque=%d nodos=%d niveles=%zu\n", s.n, theta, pasos,
           sizeof(real) == 8 ? "double" : "float", warp ? "warp" : "hilo", aleatoria ? "aleatoria" : "morton", bloque, s.nodos, s.nivel_ini.size() - 1);
    printf("tiempo total      %9.3f s\n", total);
    const char *nombres[5] = {"ordenar", "construir arbol", "masas y COM", "recorrido", "integracion"};
    const double v[5] = {t.ordenar, t.construir, t.masas, t.fuerzas, t.integ};
    for (int k = 0; k < 5; k++) printf("  %-16s%9.3f s (%4.1f %%)\n", nombres[k], v[k], 100 * v[k] / total);
    if (calc_e) printf("energia: E0=%.9e  E1=%.9e  deriva relativa=%.3e\n", E0, E1, deriva);
    printf("RESUMEN,cuda,%d,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%s,%d,%s,%s\n", s.n, theta, pasos, total, t.ordenar, t.construir,
           t.masas, t.fuerzas, t.integ, deriva, warp ? "warp" : "hilo", bloque, sizeof(real) == 8 ? "double" : "float",
           aleatoria ? "aleatoria" : "morton");
    if (salida) guardar(salida, s);
    return 0;
}
