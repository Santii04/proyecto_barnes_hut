/*
 * nbody_seq.c - Referencia SECUENCIAL del proyecto N cuerpos con Barnes-Hut.
 *
 * Es la base de las demás versiones (OpenMP, MPI, CUDA, Python):
 *   - define qué es "correcto" (fuerzas contra la suma directa y energía),
 *   - fija el "mejor tiempo secuencial" para calcular el speedup (Unidad 3),
 *   - separa cada fase para poder medirla y paralelizarla.
 *
 * Modos:
 *   simular   100 pasos con Barnes-Hut (leapfrog)
 *   directa   lo mismo pero con la suma directa O(N^2)
 *   verificar fuerzas Barnes-Hut contra suma directa para varios theta
 *
 * Compilar:  make        Uso:  ./nbody_seq modo datos.txt [opciones]
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef double real;          /* cambiar a float para probar precisión simple */
#define G 1.0                 /* constante gravitacional (enunciado) */
#define MAX_DEPTH 40          /* límite de profundidad del árbol (partículas repetidas) */
#define PILA_MAX (8 * (MAX_DEPTH + 2))

/* ------------------------------------------------------------------ datos */

/* Cubo raíz. mn = esquina mínima; lado = mayor extensión de los datos; cubo = lado del cubo que se usa
 * (un poco mayor, para que ninguna partícula quede en el borde por redondeo). Las claves de Morton y
 * el árbol usan la MISMA caja, así que cada celda del árbol es un prefijo de la clave. */
typedef struct { real mn[3], mx[3], lado, cubo; } Caja;

/* Estructura de arreglos (SoA): cada magnitud en su arreglo plano. */
typedef struct {
    int n;
    real *x, *y, *z, *vx, *vy, *vz, *m, *ax, *ay, *az;
    int *next;                /* lista enlazada de partículas dentro de una hoja */
    int *id;                  /* índice original (el orden cambia al ordenar por Morton) */
    uint64_t *clave;          /* claves de Morton (ordenadas, alineadas con las partículas) */
    Caja caja;                /* caja con la que se calcularon las claves */
    int claves_validas;       /* 1 solo justo después de ordenar_morton */
} Sistema;

typedef struct {
    real gx, gy, gz;          /* centro geométrico de la celda */
    real h;                   /* medio lado */
    real m, cx, cy, cz;       /* masa total y centro de masa */
    int child[8];             /* índices de los hijos (-1 = no existe) */
    int body;                 /* hoja: primera partícula de la lista (-1 = vacía) */
    int hoja;
} Nodo;

typedef struct { Nodo *nodo; int n, cap; } Arbol;

typedef struct { double build, com, fuerzas, integ, ordenar; } Tiempos;

static double ahora(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void *reservar(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "sin memoria\n"); exit(1); }
    return p;
}

/* ------------------------------------------------------------- lectura */

/* Lee N filas con 7 columnas: x y z vx vy vz m. Ignora líneas vacías o con '#'. */
static int leer_datos(const char *ruta, Sistema *s) {
    FILE *f = fopen(ruta, "r");
    if (!f) { perror(ruta); return 0; }
    int cap = 1024, n = 0;
    real *c[7];
    for (int k = 0; k < 7; k++) c[k] = reservar(cap * sizeof(real));
    char linea[512];
    while (fgets(linea, sizeof linea, f)) {
        const char *p = linea;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\n' || *p == '\0' || *p == '#') continue;
        double v[7];
        if (sscanf(linea, "%lf %lf %lf %lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 7) {
            fprintf(stderr, "%s: fila %d no tiene 7 columnas\n", ruta, n + 1);
            fclose(f);
            return 0;
        }
        if (n == cap) {
            cap *= 2;
            for (int k = 0; k < 7; k++) c[k] = realloc(c[k], cap * sizeof(real));
        }
        for (int k = 0; k < 7; k++) c[k][n] = v[k];
        n++;
    }
    fclose(f);
    s->n = n;
    s->x = c[0]; s->y = c[1]; s->z = c[2]; s->vx = c[3]; s->vy = c[4]; s->vz = c[5]; s->m = c[6];
    s->ax = reservar(n * sizeof(real)); s->ay = reservar(n * sizeof(real)); s->az = reservar(n * sizeof(real));
    s->next = reservar(n * sizeof(int));
    s->id = reservar(n * sizeof(int));
    for (int i = 0; i < n; i++) s->id[i] = i;
    s->clave = reservar(n * sizeof(uint64_t));
    s->claves_validas = 0;
    return n >= 2;
}

static void guardar_datos(const char *ruta, const Sistema *s) {
    FILE *f = fopen(ruta, "w");
    if (!f) { perror(ruta); return; }
    int *pos = reservar(s->n * sizeof(int));        /* pos[id original] = posición actual */
    for (int i = 0; i < s->n; i++) pos[s->id[i]] = i;
    for (int k = 0; k < s->n; k++) {                /* se escribe en el orden del archivo de entrada */
        int i = pos[k];
        fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                (double)s->x[i], (double)s->y[i], (double)s->z[i],
                (double)s->vx[i], (double)s->vy[i], (double)s->vz[i], (double)s->m[i]);
    }
    free(pos);
    fclose(f);
}

/* ------------------------------------------------------- interacción */

/* Aceleración que produce una masa mj situada en (dx,dy,dz) respecto de la partícula.
 * Con suavizado: a = G*mj*d / (|d|^2 + eps^2)^(3/2) */
static inline void interaccion(real dx, real dy, real dz, real mj, real eps2,
                               real *ax, real *ay, real *az) {
    real r2 = dx * dx + dy * dy + dz * dz + eps2;
    real inv = 1.0 / sqrt(r2);
    real f = G * mj * inv * inv * inv;
    *ax += f * dx; *ay += f * dy; *az += f * dz;
}

/* ------------------------------------------------------------- árbol */

static int nuevo_nodo(Arbol *t, real gx, real gy, real gz, real h) {
    if (t->n == t->cap) {
        t->cap *= 2;
        t->nodo = realloc(t->nodo, (size_t)t->cap * sizeof(Nodo));
        if (!t->nodo) { fprintf(stderr, "sin memoria\n"); exit(1); }
    }
    Nodo *p = &t->nodo[t->n];
    p->gx = gx; p->gy = gy; p->gz = gz; p->h = h;
    p->m = p->cx = p->cy = p->cz = 0;
    for (int k = 0; k < 8; k++) p->child[k] = -1;
    p->body = -1;
    p->hoja = 1;
    return t->n++;
}

static inline int octante(const Nodo *n, real x, real y, real z) {
    return (x >= n->gx) | ((y >= n->gy) << 1) | ((z >= n->gz) << 2);   /* >=: igual que el floor de la clave */
}

static void insertar(Arbol *t, int nodo, int i, int prof, Sistema *s);

static void insertar_en_hijo(Arbol *t, int nodo, int i, int prof, Sistema *s) {
    int oct = octante(&t->nodo[nodo], s->x[i], s->y[i], s->z[i]);
    if (t->nodo[nodo].child[oct] < 0) {
        Nodo p = t->nodo[nodo];                 /* copia: nuevo_nodo puede mover el arreglo */
        real q = p.h * 0.5;
        int c = nuevo_nodo(t, p.gx + ((oct & 1) ? q : -q), p.gy + ((oct & 2) ? q : -q),
                           p.gz + ((oct & 4) ? q : -q), q);
        t->nodo[nodo].child[oct] = c;
    }
    insertar(t, t->nodo[nodo].child[oct], i, prof + 1, s);
}

/* Inserta la partícula i en el subárbol de 'nodo'. Una hoja vacía la recibe; una hoja ocupada
 * se divide en 8 y se reinsertan sus partículas. A profundidad MAX_DEPTH la hoja guarda
 * varias partículas en lista (así termina aunque haya partículas en el mismo punto). */
static void insertar(Arbol *t, int nodo, int i, int prof, Sistema *s) {
    if (t->nodo[nodo].hoja) {
        Nodo *n = &t->nodo[nodo];
        if (n->body < 0) { n->body = i; s->next[i] = -1; return; }
        if (prof >= MAX_DEPTH) { s->next[i] = n->body; n->body = i; return; }
        int lista = n->body;
        n->body = -1;
        n->hoja = 0;
        while (lista >= 0) {
            int j = lista;
            lista = s->next[j];
            insertar_en_hijo(t, nodo, j, prof, s);
        }
    }
    insertar_en_hijo(t, nodo, i, prof, s);
}

/* Cubo que contiene a todas las partículas: mínimos y máximos REALES de los datos. */
static Caja calcular_caja(const Sistema *s) {
    Caja c;
    c.mn[0] = c.mx[0] = s->x[0]; c.mn[1] = c.mx[1] = s->y[0]; c.mn[2] = c.mx[2] = s->z[0];
    for (int i = 1; i < s->n; i++) {
        const real p[3] = {s->x[i], s->y[i], s->z[i]};
        for (int k = 0; k < 3; k++) {
            if (p[k] < c.mn[k]) c.mn[k] = p[k];
            if (p[k] > c.mx[k]) c.mx[k] = p[k];
        }
    }
    c.lado = fmax(c.mx[0] - c.mn[0], fmax(c.mx[1] - c.mn[1], c.mx[2] - c.mn[2]));
    c.cubo = c.lado * (1.0 + 1e-9) + 1e-12;
    return c;
}

/* Constructor A: inserción partícula a partícula (no necesita que estén ordenadas). */
static void construir_por_insercion(Arbol *t, Sistema *s) {
    Caja c = calcular_caja(s);
    real h = 0.5 * c.cubo;
    t->n = 0;
    nuevo_nodo(t, c.mn[0] + h, c.mn[1] + h, c.mn[2] + h, h);
    for (int i = 0; i < s->n; i++) insertar(t, 0, i, 0, s);
}

#define NIVELES 21            /* niveles que distingue la clave de Morton (21 bits por eje) */

/* Constructor B: a partir de las partículas ORDENADAS por Morton. El subárbol de una celda son las
 * partículas [lo,hi) que comparten los primeros 3*nivel bits de la clave: es un rango contiguo, y
 * sus 8 hijos son 8 subrangos que se encuentran por búsqueda binaria. Sin candados ni reinserción.
 * Una celda con una sola partícula (o del nivel más fino) es una hoja; si en esa celda mínima hay
 * varias, quedan en una lista (igual que el límite de profundidad del otro constructor). */
static int construir_rango(Arbol *t, Sistema *s, int lo, int hi, int nivel, real gx, real gy, real gz, real h) {
    int idx = nuevo_nodo(t, gx, gy, gz, h);
    if (hi - lo == 1 || nivel == NIVELES) {
        int cabeza = -1;
        for (int i = hi - 1; i >= lo; i--) { s->next[i] = cabeza; cabeza = i; }
        t->nodo[idx].body = cabeza;
        return idx;
    }
    int sh = 3 * (NIVELES - 1 - nivel);
    int lim[9];
    lim[0] = lo; lim[8] = hi;
    for (int o = 1; o < 8; o++) {                 /* primer índice cuyo octante es >= o */
        int a = lim[o - 1], b = hi;
        while (a < b) {
            int m = a + (b - a) / 2;
            if (((s->clave[m] >> sh) & 7) >= (uint64_t)o) b = m; else a = m + 1;
        }
        lim[o] = a;
    }
    t->nodo[idx].hoja = 0;
    real q = 0.5 * h;
    for (int o = 0; o < 8; o++) {
        if (lim[o + 1] == lim[o]) continue;
        int hijo = construir_rango(t, s, lim[o], lim[o + 1], nivel + 1, gx + ((o & 1) ? q : -q),
                                   gy + ((o & 2) ? q : -q), gz + ((o & 4) ? q : -q), q);
        t->nodo[idx].child[o] = hijo;
    }
    return idx;
}

static int g_arbol_morton = 1;       /* 1 = constructor B cuando las claves son válidas */

/* Fase 1: construir el árbol (la caja raíz se recalcula cada paso). */
static void construir_arbol(Arbol *t, Sistema *s) {
    if (g_arbol_morton && s->claves_validas) {
        Caja c = s->caja;
        real h = 0.5 * c.cubo;
        t->n = 0;
        construir_rango(t, s, 0, s->n, 0, c.mn[0] + h, c.mn[1] + h, c.mn[2] + h, h);
    } else {
        construir_por_insercion(t, s);
    }
}

/* ------------------------------------------------------------ Morton */

/* Separa los 21 bits de x dejando dos ceros entre cada bit: ...b2 b1 b0 -> ..0 0 b2 0 0 b1 0 0 b0 */
static inline uint64_t separar3(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8)  & 0x100f00f00f00f00fULL;
    x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;
    return x;
}

/* Clave de Morton de 63 bits: se cuantiza cada coordenada a 21 bits dentro de la caja raíz y se
 * intercalan los bits (x en el bit 0, y en el 1, z en el 2, igual que 'octante'). Así los 3 bits
 * más altos son el octante de la raíz, los siguientes el del nivel 2, etc.: ordenar por clave
 * equivale a recorrer el octree en profundidad. */
static inline uint64_t clave_morton(const Caja *c, real x, real y, real z) {
    const double esc = (c->cubo > 0 ? 2097152.0 / c->cubo : 0.0);   /* 2^21: subdivisión binaria exacta del cubo */
    uint64_t q[3];
    const real v[3] = {x, y, z};
    for (int k = 0; k < 3; k++) {
        double u = (v[k] - c->mn[k]) * esc;
        q[k] = u <= 0 ? 0 : (u >= 2097151.0 ? 2097151ULL : (uint64_t)u);
    }
    return separar3(q[0]) | (separar3(q[1]) << 1) | (separar3(q[2]) << 2);
}

/* Ordenamiento radix (LSD) por la clave: 4 pasadas de 16 bits, O(N), estable. Devuelve el orden en idx. */
static void ordenar_por_clave(uint64_t *clave, int *idx, int n) {
    uint64_t *c2 = reservar(n * sizeof(uint64_t));
    int *i2 = reservar(n * sizeof(int));
    size_t *cuenta = reservar(65537 * sizeof(size_t));
    for (int pasada = 0; pasada < 4; pasada++) {
        int sh = 16 * pasada;
        memset(cuenta, 0, 65537 * sizeof(size_t));
        for (int i = 0; i < n; i++) cuenta[((clave[i] >> sh) & 0xffff) + 1]++;
        for (int d = 0; d < 65536; d++) cuenta[d + 1] += cuenta[d];
        for (int i = 0; i < n; i++) {
            size_t pos = cuenta[(clave[i] >> sh) & 0xffff]++;
            c2[pos] = clave[i]; i2[pos] = idx[i];
        }
        memcpy(clave, c2, n * sizeof(uint64_t));
        memcpy(idx, i2, n * sizeof(int));
    }
    free(c2); free(i2); free(cuenta);
}

static void permutar_real(real *a, const int *idx, real *tmp, int n) {
    for (int i = 0; i < n; i++) tmp[i] = a[idx[i]];
    memcpy(a, tmp, n * sizeof(real));
}

/* Reordena las partículas por clave de Morton: posiciones, velocidades, masas e id.
 * (No permuta las aceleraciones: se llama justo antes de recalcularlas.) */
static void ordenar_morton(Sistema *s, Tiempos *tm) {
    double t0 = ahora();
    int n = s->n;
    Caja c = calcular_caja(s);
    uint64_t *clave = reservar(n * sizeof(uint64_t));
    int *idx = reservar(n * sizeof(int));
    for (int i = 0; i < n; i++) { clave[i] = clave_morton(&c, s->x[i], s->y[i], s->z[i]); idx[i] = i; }
    ordenar_por_clave(clave, idx, n);
    real *tmp = reservar(n * sizeof(real));
    permutar_real(s->x, idx, tmp, n);  permutar_real(s->y, idx, tmp, n);  permutar_real(s->z, idx, tmp, n);
    permutar_real(s->vx, idx, tmp, n); permutar_real(s->vy, idx, tmp, n); permutar_real(s->vz, idx, tmp, n);
    permutar_real(s->m, idx, tmp, n);
    int *tid = reservar(n * sizeof(int));
    for (int i = 0; i < n; i++) tid[i] = s->id[idx[i]];
    memcpy(s->id, tid, n * sizeof(int));
    memcpy(s->clave, clave, n * sizeof(uint64_t));      /* claves ya ordenadas */
    s->caja = c;
    s->claves_validas = 1;
    free(tid); free(tmp); free(clave); free(idx);
    if (tm) tm->ordenar += ahora() - t0;
}

/* Fase 2: masa total y centro de masa de cada celda (de abajo hacia arriba). */
static void calcular_masas(Arbol *t, int nodo, const Sistema *s) {
    Nodo *n = &t->nodo[nodo];
    real m = 0, cx = 0, cy = 0, cz = 0;
    if (n->hoja) {
        for (int j = n->body; j >= 0; j = s->next[j]) {
            m += s->m[j]; cx += s->m[j] * s->x[j]; cy += s->m[j] * s->y[j]; cz += s->m[j] * s->z[j];
        }
    } else {
        for (int k = 0; k < 8; k++) {
            int c = n->child[k];
            if (c < 0) continue;
            calcular_masas(t, c, s);
            const Nodo *h = &t->nodo[c];
            m += h->m; cx += h->m * h->cx; cy += h->m * h->cy; cz += h->m * h->cz;
        }
    }
    n->m = m;
    if (m > 0) { n->cx = cx / m; n->cy = cy / m; n->cz = cz / m; }
}

/* Fase 3 (por partícula): recorrido del árbol con pila explícita (sin recursión: es la
 * forma que luego se usa en GPU). Devuelve cuántos nodos visitó (indicador de carga). */
static long fuerza_arbol(const Arbol *t, const Sistema *s, int i, real theta, real eps2,
                         real *ax, real *ay, real *az) {
    real xi = s->x[i], yi = s->y[i], zi = s->z[i], th2 = theta * theta;
    real fx = 0, fy = 0, fz = 0;
    int pila[PILA_MAX], sp = 0;
    long visitados = 0;
    pila[sp++] = 0;
    while (sp > 0) {
        const Nodo *n = &t->nodo[pila[--sp]];
        visitados++;
        if (n->m <= 0) continue;
        if (n->hoja) {
            for (int j = n->body; j >= 0; j = s->next[j])
                if (j != i) interaccion(s->x[j] - xi, s->y[j] - yi, s->z[j] - zi, s->m[j], eps2, &fx, &fy, &fz);
            continue;
        }
        real dx = n->cx - xi, dy = n->cy - yi, dz = n->cz - zi;
        real d2 = dx * dx + dy * dy + dz * dz;
        real lado = 2.0 * n->h;
        /* Nunca se aproxima una celda que contiene a la propia partícula. */
        int contiene = fabs(xi - n->gx) <= n->h && fabs(yi - n->gy) <= n->h && fabs(zi - n->gz) <= n->h;
        if (!contiene && lado * lado < th2 * d2) {      /* s/d < theta  <=>  s^2 < theta^2 d^2 */
            interaccion(dx, dy, dz, n->m, eps2, &fx, &fy, &fz);
        } else {
            for (int k = 0; k < 8; k++)
                if (n->child[k] >= 0) pila[sp++] = n->child[k];
        }
    }
    *ax = fx; *ay = fy; *az = fz;
    return visitados;
}

/* Todas las aceleraciones con Barnes-Hut. 'visitas' (opcional) guarda el trabajo por partícula. */
static void fuerzas_bh(Arbol *t, Sistema *s, real theta, real eps, Tiempos *tm, long *visitas) {
    double t0 = ahora();
    construir_arbol(t, s);
    double t1 = ahora();
    calcular_masas(t, 0, s);
    double t2 = ahora();
    real eps2 = eps * eps;
    for (int i = 0; i < s->n; i++) {
        long v = fuerza_arbol(t, s, i, theta, eps2, &s->ax[i], &s->ay[i], &s->az[i]);
        if (visitas) visitas[i] = v;
    }
    double t3 = ahora();
    if (tm) { tm->build += t1 - t0; tm->com += t2 - t1; tm->fuerzas += t3 - t2; }
}

/* Referencia: suma directa O(N^2). */
static void fuerzas_directas(Sistema *s, real eps, Tiempos *tm) {
    double t0 = ahora();
    real eps2 = eps * eps;
    for (int i = 0; i < s->n; i++) {
        real fx = 0, fy = 0, fz = 0;
        for (int j = 0; j < s->n; j++)
            if (j != i) interaccion(s->x[j] - s->x[i], s->y[j] - s->y[i], s->z[j] - s->z[i], s->m[j], eps2, &fx, &fy, &fz);
        s->ax[i] = fx; s->ay[i] = fy; s->az[i] = fz;
    }
    if (tm) tm->fuerzas += ahora() - t0;
}

/* ------------------------------------------------------- integración */

/* Leapfrog kick-drift-kick: 1 evaluación de fuerzas por paso, simpléctico, 2.º orden. */
static void kick(Sistema *s, real dt2) {
    for (int i = 0; i < s->n; i++) { s->vx[i] += dt2 * s->ax[i]; s->vy[i] += dt2 * s->ay[i]; s->vz[i] += dt2 * s->az[i]; }
}
static void drift(Sistema *s, real dt) {
    for (int i = 0; i < s->n; i++) { s->x[i] += dt * s->vx[i]; s->y[i] += dt * s->vy[i]; s->z[i] += dt * s->vz[i]; }
}

/* ------------------------------------------------------------ energía */

/* K = sum 1/2 m v^2   U = -G sum_{i<j} m_i m_j / sqrt(r^2 + eps^2)   (coherente con la fuerza) */
static void energia(const Sistema *s, real eps, double *K, double *U) {
    double k = 0, u = 0;
    real eps2 = eps * eps;
    for (int i = 0; i < s->n; i++) {
        k += 0.5 * s->m[i] * (s->vx[i] * s->vx[i] + s->vy[i] * s->vy[i] + s->vz[i] * s->vz[i]);
        for (int j = i + 1; j < s->n; j++) {
            real dx = s->x[j] - s->x[i], dy = s->y[j] - s->y[i], dz = s->z[j] - s->z[i];
            u -= G * s->m[i] * s->m[j] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
    }
    *K = k; *U = u;
}

/* ------------------------------------------------------- verificación */

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int verificar(Sistema *s, real eps, int morton) {
    int n = s->n;
    if (morton) ordenar_morton(s, NULL);      /* así se prueba también el constructor basado en Morton */
    if (n > 20000) fprintf(stderr, "aviso: verificar usa la suma directa O(N^2); con N=%d tardará.\n", n);
    Arbol t = {reservar(sizeof(Nodo) * (4 * (size_t)n + 64)), 0, 4 * n + 64};
    real *ref = reservar(3 * n * sizeof(real));
    fuerzas_directas(s, eps, NULL);
    for (int i = 0; i < n; i++) { ref[3 * i] = s->ax[i]; ref[3 * i + 1] = s->ay[i]; ref[3 * i + 2] = s->az[i]; }
    double *err = reservar(n * sizeof(double));
    long *vis = reservar(n * sizeof(long));
    const real thetas[] = {0.0, 0.3, 0.5, 0.8};
    int ok = 1;
    printf("N=%d  eps=%g  orden=%s  arbol=%s\n", n, (double)eps, morton ? "morton" : "ninguno",
           (morton && g_arbol_morton) ? "morton" : "insercion");
    printf("%6s %12s %12s %12s %12s %10s %10s %8s\n", "theta", "err_global", "err_mediana", "err_media", "err_max",
           "visitas/p", "max/media", "nodos");
    for (int k = 0; k < 4; k++) {
        fuerzas_bh(&t, s, thetas[k], eps, NULL, vis);
        double num = 0, den = 0, suma = 0;
        for (int i = 0; i < n; i++) {
            double dx = s->ax[i] - ref[3 * i], dy = s->ay[i] - ref[3 * i + 1], dz = s->az[i] - ref[3 * i + 2];
            double a2 = ref[3 * i] * ref[3 * i] + ref[3 * i + 1] * ref[3 * i + 1] + ref[3 * i + 2] * ref[3 * i + 2];
            double d2 = dx * dx + dy * dy + dz * dz;
            num += d2; den += a2;
            err[i] = a2 > 0 ? sqrt(d2 / a2) : 0.0;
            suma += err[i];
        }
        qsort(err, n, sizeof(double), cmp_double);
        double global = den > 0 ? sqrt(num / den) : 0, mx = err[n - 1];
        double vm = 0; long vmax = 0;
        for (int i = 0; i < n; i++) { vm += vis[i]; if (vis[i] > vmax) vmax = vis[i]; }
        vm /= n;
        printf("%6.2f %12.3e %12.3e %12.3e %12.3e %10.1f %10.2f %8d\n", (double)thetas[k], global, err[n / 2],
               suma / n, mx, vm, vmax / vm, t.n);
        if (thetas[k] == 0.0 && global > 1e-9) ok = 0;   /* theta=0 debe coincidir con la suma directa */
    }
    printf("theta=0 coincide con la suma directa: %s\n", ok ? "SI" : "NO  <-- hay un error");
    free(t.nodo); free(ref); free(err); free(vis);
    return ok;
}

/* ----------------------------------------------------- balance de carga */

/* ¿Qué tan parejo queda el trabajo si se reparten las partículas en p bloques CONTIGUOS?
 * Trabajo de una partícula = nodos que visita su recorrido. Se compara:
 *   - reparto por cantidad: p bloques con las mismas partículas;
 *   - reparto por costo:    cortes donde el trabajo acumulado alcanza W/p.
 * desbalance = (trabajo del bloque más cargado) / (trabajo medio). 1,00 = perfecto.
 * El tiempo de un paso paralelo lo fija el bloque más cargado, así que
 * speedup máximo ~ p / desbalance. */
static void balance(Sistema *s, real theta, real eps, int morton) {
    int n = s->n;
    if (morton) ordenar_morton(s, NULL);
    Arbol t = {reservar(sizeof(Nodo) * (4 * (size_t)n + 64)), 0, 4 * n + 64};
    long *vis = reservar(n * sizeof(long));
    fuerzas_bh(&t, s, theta, eps, NULL, vis);
    double W = 0, vmax = 0;
    for (int i = 0; i < n; i++) { W += vis[i]; if (vis[i] > vmax) vmax = vis[i]; }
    printf("N=%d orden=%s theta=%g  trabajo total=%.3e nodos  max/media por particula=%.2f\n",
           n, morton ? "morton" : "ninguno", (double)theta, W, vmax / (W / n));
    printf("%4s %22s %22s\n", "p", "desbalance por cantidad", "desbalance por costo");
    const int ps[] = {2, 4, 8, 16, 32, 64};
    for (int q = 0; q < 6; q++) {
        int p = ps[q];
        double *bc = calloc(p, sizeof(double)), *bk = calloc(p, sizeof(double));
        double pref = 0;
        for (int i = 0; i < n; i++) {
            int kc = (int)((long)i * p / n);
            int kk = (int)((pref + 0.5 * vis[i]) * p / W);
            if (kk >= p) kk = p - 1;
            bc[kc] += vis[i]; bk[kk] += vis[i];
            pref += vis[i];
        }
        double mc = 0, mk = 0;
        for (int k = 0; k < p; k++) { if (bc[k] > mc) mc = bc[k]; if (bk[k] > mk) mk = bk[k]; }
        printf("%4d %22.2f %22.2f\n", p, mc / (W / p), mk / (W / p));
        free(bc); free(bk);
    }
    free(t.nodo); free(vis);
}

/* ------------------------------------------------------------ programa */

static void uso(void) {
    fprintf(stderr,
        "Uso: nbody_seq <modo> <datos.txt> [opciones]\n"
        "  modos:    simular | directa | verificar | balance\n"
        "  --theta T   criterio de apertura (0.5)     --eps E   suavizado (0.05)\n"
        "  --dt DT     paso de tiempo (0.001)         --pasos P número de pasos (100)\n"
        "  --salida F  guarda el estado final         --energia si|no|auto (auto)\n"
        "  --orden morton|ninguno  reordena las particulas por clave de Morton (morton)\n"
        "  --cada K    reordena cada K pasos (1)\n"
        "  --arbol morton|insercion  como se construye el arbol (morton; usa insercion si las claves no son validas)\n");
}

int main(int argc, char **argv) {
    if (argc < 3) { uso(); return 2; }
    const char *modo = argv[1], *ruta = argv[2], *salida = NULL, *en = "auto";
    real theta = 0.5, eps = 0.05, dt = 0.001;
    int pasos = 100, cada = 1, morton = 1;      /* Morton por defecto: es el mejor secuencial */
    for (int a = 3; a < argc; a++) {
        if (a + 1 >= argc) { uso(); return 2; }
        if (!strcmp(argv[a], "--theta")) theta = atof(argv[++a]);
        else if (!strcmp(argv[a], "--eps")) eps = atof(argv[++a]);
        else if (!strcmp(argv[a], "--dt")) dt = atof(argv[++a]);
        else if (!strcmp(argv[a], "--pasos")) pasos = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--salida")) salida = argv[++a];
        else if (!strcmp(argv[a], "--energia")) en = argv[++a];
        else if (!strcmp(argv[a], "--cada")) cada = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--arbol")) {
            const char *o = argv[++a];
            if (!strcmp(o, "morton")) g_arbol_morton = 1;
            else if (!strcmp(o, "insercion")) g_arbol_morton = 0;
            else { uso(); return 2; }
        }
        else if (!strcmp(argv[a], "--orden")) {
            const char *o = argv[++a];
            if (!strcmp(o, "morton")) morton = 1;
            else if (!strcmp(o, "ninguno")) morton = 0;
            else { uso(); return 2; }
        }
        else { uso(); return 2; }
    }
    if (eps <= 0) { fprintf(stderr, "eps debe ser > 0 (suavizado)\n"); return 2; }
    if (cada < 1) { fprintf(stderr, "--cada debe ser >= 1\n"); return 2; }

    Sistema s;
    if (!leer_datos(ruta, &s)) { fprintf(stderr, "no se pudieron leer al menos 2 partículas\n"); return 1; }
    if (!strcmp(modo, "verificar")) return verificar(&s, eps, morton) ? 0 : 1;
    if (!strcmp(modo, "balance")) { balance(&s, theta, eps, morton); return 0; }
    int directa = !strcmp(modo, "directa");
    if (!directa && strcmp(modo, "simular")) { uso(); return 2; }

    int calc_e = !strcmp(en, "si") || (!strcmp(en, "auto") && s.n <= 30000);
    double K0 = 0, U0 = 0, K1 = 0, U1 = 0;
    if (calc_e) energia(&s, eps, &K0, &U0);

    Arbol t = {reservar(sizeof(Nodo) * (4 * (size_t)s.n + 64)), 0, 4 * s.n + 64};
    Tiempos tm = {0, 0, 0, 0, 0};
    if (directa) morton = 0;            /* en la suma directa el orden no importa */
    double inicio = ahora();

    if (morton) ordenar_morton(&s, &tm);
    if (directa) fuerzas_directas(&s, eps, &tm); else fuerzas_bh(&t, &s, theta, eps, &tm, NULL);
    for (int p = 0; p < pasos; p++) {
        double a = ahora();
        kick(&s, 0.5 * dt);
        drift(&s, dt);
        tm.integ += ahora() - a;
        /* Se reordena justo antes de recalcular fuerzas (las aceleraciones se vuelven a calcular). */
        if (morton && (p + 1) % cada == 0) ordenar_morton(&s, &tm); else s.claves_validas = 0;   /* claves obsoletas */
        if (directa) fuerzas_directas(&s, eps, &tm); else fuerzas_bh(&t, &s, theta, eps, &tm, NULL);
        a = ahora();
        kick(&s, 0.5 * dt);
        tm.integ += ahora() - a;
    }
    double total = ahora() - inicio;
    if (calc_e) energia(&s, eps, &K1, &U1);

    printf("modo=%s N=%d theta=%g eps=%g dt=%g pasos=%d orden=%s cada=%d arbol=%s\n", modo, s.n, (double)theta, (double)eps, (double)dt,
           pasos, morton ? "morton" : "ninguno", cada, (g_arbol_morton && morton && cada == 1) ? "morton" : "insercion");
    printf("tiempo total      %9.3f s\n", total);
    if (morton) printf("  ordenar Morton  %9.3f s (%4.1f %%)\n", tm.ordenar, 100 * tm.ordenar / total);
    if (!directa) {
        printf("  construir arbol %9.3f s (%4.1f %%)\n", tm.build, 100 * tm.build / total);
        printf("  masas y COM     %9.3f s (%4.1f %%)\n", tm.com, 100 * tm.com / total);
    }
    printf("  fuerzas         %9.3f s (%4.1f %%)\n", tm.fuerzas, 100 * tm.fuerzas / total);
    printf("  integracion     %9.3f s (%4.1f %%)\n", tm.integ, 100 * tm.integ / total);
    double f_ser = directa ? 0 : (tm.build + tm.com + tm.integ + tm.ordenar) / total;
    if (!directa) printf("  fraccion no-fuerzas (cota de f en Amdahl) = %.3f\n", f_ser);
    double drift_e = 0;
    if (calc_e) {
        double E0 = K0 + U0, E1 = K1 + U1;
        drift_e = fabs((E1 - E0) / E0);
        printf("energia: E0=%.9e  E1=%.9e  deriva relativa=%.3e\n", E0, E1, drift_e);
    } else printf("energia: no calculada (N grande; use --energia si)\n");
    printf("RESUMEN,%s,%d,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%.6f,%s\n", modo, s.n, (double)theta, pasos, total,
           tm.build, tm.com, tm.fuerzas, tm.integ, drift_e, tm.ordenar, morton ? "morton" : "ninguno");

    if (salida) guardar_datos(salida, &s);
    return 0;
}
