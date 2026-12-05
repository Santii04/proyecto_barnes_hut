/*
 * nbody_mpi.c - N cuerpos con Barnes-Hut sobre memoria DISTRIBUIDA (MPI).
 *
 * Cada paso:
 *   1. Caja global (Allreduce de mínimos y máximos) y claves de Morton.
 *   2. Reparto: cada proceso es dueño de un RANGO contiguo de claves. Los cortes se buscan por
 *      bisección sobre las claves, para que cada proceso reciba el mismo COSTO (nodos visitados en
 *      el paso anterior). Las partículas viajan con MPI_Alltoallv.
 *   3. Árbol esencial local (LET): a cada otro proceso se le envían solo las celdas que él puede
 *      aceptar desde TODA su caja (criterio s/d < theta con la distancia mínima), y únicamente celdas
 *      "completas" (cuyo rango de claves cabe en el rango del emisor). Si no, se abren; al final se
 *      envían partículas sueltas. Nadie replica el árbol completo.
 *   4. Cada proceso arma su árbol con sus partículas y lo recibido; es el MISMO árbol que el global
 *      en las partes que recorre, así que las fuerzas son las mismas que en la versión secuencial.
 *
 * Solo comunicaciones colectivas, llamadas en el mismo orden por todos: no hay deadlock por orden
 * de send/recv.
 *
 * Compilar: make     Uso: mpiexec -n P ./nbody_mpi simular|verificar datos.txt [opciones]
 */
#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 1.0
#define NIVELES 21                       /* niveles de la clave de Morton (21 bits por eje) */
#define PILA_MAX (8 * (NIVELES + 3))
#define FIN_CLAVES ((uint64_t)1 << 63)

typedef struct { double x, y, z, vx, vy, vz, m, trabajo; uint64_t clave; int64_t id; } Part;
/* Lo que viaja en el LET: una partícula (nivel = NIVELES) o una celda completa (nivel < NIVELES). */
typedef struct { uint64_t clave; double x, y, z, m; int32_t nivel, relleno; } Item;
typedef struct { double gx, gy, gz, h, m, cx, cy, cz; int child[8]; int body, hoja, pseudo; } Nodo;
typedef struct { Nodo *nodo; int n, cap; } Arbol;
typedef struct { double mn[3], cubo; } Caja;
/* Entradas de un árbol (SoA): partículas propias o importadas y celdas remotas. */
typedef struct { int n; uint64_t *clave; int32_t *nivel; double *x, *y, *z, *m; int *next; } Entradas;

typedef struct {
    double theta, eps;
    int replicado;                       /* 1 = enviar TODAS las partículas (línea base) */
    int por_costo;                       /* 1 = cortes por costo (o tiempo); 0 = por cantidad */
    int por_tiempo;                      /* 1 = el costo se mide en segundos de cada proceso */
    int bits;                            /* bits de clave que resuelve cada ronda de la búsqueda de cortes */
} Config;

typedef struct {
    double part, let, arbol, fuerzas, integ;
    double espera, cortes;               /* espera al empezar el paso; búsqueda de cortes (dentro de part) */
    double bytes_let;                    /* bytes del LET enviados (acumulado) */
    double bytes_part;                   /* bytes de partículas que cambiaron de proceso */
    long pseudo_abiertas;                /* debe quedar en 0: celda remota que habría que abrir */
    int evaluaciones;
} Metricas;

static int rango, P;
static MPI_Datatype T_PART, T_ITEM;

static void *reservar(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "[%d] sin memoria\n", rango); MPI_Abort(MPI_COMM_WORLD, 1); }
    return p;
}

/* ------------------------------------------------------------- Morton */

static inline uint64_t separar3(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8)  & 0x100f00f00f00f00fULL;
    x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;
    return x;
}

static inline uint64_t clave_de(const Caja *c, double x, double y, double z) {
    const double esc = c->cubo > 0 ? 2097152.0 / c->cubo : 0.0;
    const double v[3] = {x, y, z};
    uint64_t q[3];
    for (int k = 0; k < 3; k++) {
        double u = (v[k] - c->mn[k]) * esc;
        q[k] = u <= 0 ? 0 : (u >= 2097151.0 ? 2097151ULL : (uint64_t)u);
    }
    return separar3(q[0]) | (separar3(q[1]) << 1) | (separar3(q[2]) << 2);
}

/* Radix LSD estable (4 x 16 bits) que devuelve en idx el orden de las claves. */
static void orden_por_clave(const uint64_t *claves, int *idx, int n) {
    uint64_t *a = reservar(n * sizeof(uint64_t)), *b = reservar(n * sizeof(uint64_t));
    int *j = reservar(n * sizeof(int));
    size_t *cuenta = reservar(65537 * sizeof(size_t));
    for (int i = 0; i < n; i++) { a[i] = claves[i]; idx[i] = i; }
    for (int pasada = 0; pasada < 4; pasada++) {
        int sh = 16 * pasada;
        memset(cuenta, 0, 65537 * sizeof(size_t));
        for (int i = 0; i < n; i++) cuenta[((a[i] >> sh) & 0xffff) + 1]++;
        for (int d = 0; d < 65536; d++) cuenta[d + 1] += cuenta[d];
        for (int i = 0; i < n; i++) { size_t p = cuenta[(a[i] >> sh) & 0xffff]++; b[p] = a[i]; j[p] = idx[i]; }
        memcpy(a, b, n * sizeof(uint64_t));
        memcpy(idx, j, n * sizeof(int));
    }
    free(a); free(b); free(j); free(cuenta);
}

static void ordenar_particulas(Part **v, int n) {
    if (n < 2) return;                    /* un proceso puede quedarse con 0 o 1 partículas */
    uint64_t *k = reservar(n * sizeof(uint64_t));
    int *idx = reservar(n * sizeof(int));
    for (int i = 0; i < n; i++) k[i] = (*v)[i].clave;
    orden_por_clave(k, idx, n);
    Part *o = reservar(n * sizeof(Part));
    for (int i = 0; i < n; i++) o[i] = (*v)[idx[i]];
    free(*v); *v = o;
    free(k); free(idx);
}

/* Caja global: la misma definición que en la versión secuencial. */
static Caja caja_global(const Part *v, int n) {
    double mn[3] = {INFINITY, INFINITY, INFINITY}, mx[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; i++) {
        const double p[3] = {v[i].x, v[i].y, v[i].z};
        for (int k = 0; k < 3; k++) { if (p[k] < mn[k]) mn[k] = p[k]; if (p[k] > mx[k]) mx[k] = p[k]; }
    }
    double gmn[3], gmx[3];
    MPI_Allreduce(mn, gmn, 3, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(mx, gmx, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    Caja c;
    for (int k = 0; k < 3; k++) c.mn[k] = gmn[k];
    double lado = fmax(gmx[0] - gmn[0], fmax(gmx[1] - gmn[1], gmx[2] - gmn[2]));
    c.cubo = lado * (1.0 + 1e-9) + 1e-12;
    return c;
}

static int primero_no_menor(const uint64_t *k, int n, uint64_t v) {
    int a = 0, b = n;
    while (a < b) { int m = a + (b - a) / 2; if (k[m] < v) a = m + 1; else b = m; }
    return a;
}

/* Intercambio todos-con-todos de bloques ya contiguos por destino (cuentas en elementos). */
static void *intercambiar(const void *envio, const int *ncuenta, MPI_Datatype tipo, size_t tam, int *total) {
    int *rcuenta = reservar(P * sizeof(int)), *sd = reservar(P * sizeof(int)), *rd = reservar(P * sizeof(int));
    MPI_Alltoall(ncuenta, 1, MPI_INT, rcuenta, 1, MPI_INT, MPI_COMM_WORLD);
    int s = 0, r = 0;
    for (int q = 0; q < P; q++) { sd[q] = s; s += ncuenta[q]; rd[q] = r; r += rcuenta[q]; }
    void *rec = reservar((size_t)r * tam);
    MPI_Alltoallv(envio, ncuenta, sd, tipo, rec, rcuenta, rd, tipo, MPI_COMM_WORLD);
    free(rcuenta); free(sd); free(rd);
    *total = r;
    return rec;
}

/* Paso 2: ordena por clave, halla los P-1 cortes (S[0]=0 ... S[P]=2^63) y migra las partículas. */
static void repartir(Part **v, int *n, const Caja *c, uint64_t *S, const Config *cfg, Metricas *mt) {
    for (int i = 0; i < *n; i++) (*v)[i].clave = clave_de(c, (*v)[i].x, (*v)[i].y, (*v)[i].z);
    ordenar_particulas(v, *n);
    int m = *n;
    uint64_t *k = reservar(m * sizeof(uint64_t));
    double *pref = reservar((m + 1) * sizeof(double));
    pref[0] = 0;
    for (int i = 0; i < m; i++) { k[i] = (*v)[i].clave; pref[i + 1] = pref[i] + (cfg->por_costo ? (*v)[i].trabajo : 1.0); }
    double W;
    MPI_Allreduce(&pref[m], &W, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    S[0] = 0; S[P] = FIN_CLAVES;
    double tc = MPI_Wtime();
    if (P > 1) {
        /* Búsqueda de los P-1 cortes sobre el espacio de claves, todos a la vez. Cada corte es la menor
         * clave K con peso(claves < K) >= s*W/P. En cada ronda cada intervalo se divide en 2^bits
         * partes y un solo Allreduce evalúa todos los candidatos: 63/bits rondas. Con bits = 1 es una
         * bisección (63 rondas, 63 Allreduce); con bits = 8 son 8 rondas. El resultado es idéntico.
         * No depende de cómo estén distribuidas las partículas (sirve para cúmulos extremos). */
        int maxc = (1 << cfg->bits) - 1;                 /* candidatos por corte y ronda */
        uint64_t *lo = reservar(P * sizeof(uint64_t));
        double *loc = reservar((size_t)(P - 1) * maxc * sizeof(double)), *glob = reservar((size_t)(P - 1) * maxc * sizeof(double));
        for (int s = 1; s < P; s++) lo[s] = 0;
        uint64_t ancho = FIN_CLAVES;                     /* invariante: peso(<lo) < meta <= peso(<lo+ancho) */
        while (ancho > 1) {
            uint64_t sub = ancho >> cfg->bits;
            if (sub == 0) sub = 1;
            int nc = (int)(ancho / sub) - 1;
            for (int s = 1; s < P; s++)
                for (int c = 0; c < nc; c++)
                    loc[(size_t)(s - 1) * nc + c] = pref[primero_no_menor(k, m, lo[s] + (uint64_t)(c + 1) * sub)];
            MPI_Allreduce(loc, glob, (P - 1) * nc, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            for (int s = 1; s < P; s++) {
                int c = 0;
                while (c < nc && glob[(size_t)(s - 1) * nc + c] < s * W / P) c++;
                lo[s] += (uint64_t)c * sub;
            }
            ancho = sub;
        }
        for (int s = 1; s < P; s++) S[s] = lo[s] + 1;
        free(lo); free(loc); free(glob);
    }
    mt->cortes += MPI_Wtime() - tc;
    int *cuenta = reservar(P * sizeof(int));
    for (int q = 0; q < P; q++) cuenta[q] = primero_no_menor(k, m, S[q + 1]) - primero_no_menor(k, m, S[q]);
    mt->bytes_part += (double)(m - cuenta[rango]) * sizeof(Part);
    int total;
    Part *rec = intercambiar(*v, cuenta, T_PART, sizeof(Part), &total);
    free(*v); *v = rec; *n = total;
    ordenar_particulas(v, total);
    free(k); free(pref); free(cuenta);
}

/* ------------------------------------------------------------- árbol */

static Entradas nuevas_entradas(int n) {
    Entradas e;
    e.n = n;
    e.clave = reservar(n * sizeof(uint64_t)); e.nivel = reservar(n * sizeof(int32_t));
    e.x = reservar(n * sizeof(double)); e.y = reservar(n * sizeof(double)); e.z = reservar(n * sizeof(double));
    e.m = reservar(n * sizeof(double)); e.next = reservar(n * sizeof(int));
    return e;
}
static void liberar_entradas(Entradas *e) {
    free(e->clave); free(e->nivel); free(e->x); free(e->y); free(e->z); free(e->m); free(e->next);
}

static int nuevo_nodo(Arbol *t, double gx, double gy, double gz, double h) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 1024;
        t->nodo = realloc(t->nodo, (size_t)t->cap * sizeof(Nodo));
        if (!t->nodo) { fprintf(stderr, "[%d] sin memoria\n", rango); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    Nodo *p = &t->nodo[t->n];
    p->gx = gx; p->gy = gy; p->gz = gz; p->h = h;
    p->m = p->cx = p->cy = p->cz = 0;
    for (int k = 0; k < 8; k++) p->child[k] = -1;
    p->body = -1; p->hoja = 1; p->pseudo = 0;
    return t->n++;
}

/* Subárbol de las entradas [lo,hi) (ordenadas por clave) en una celda de nivel 'nivel'. */
static int construir(Arbol *t, Entradas *e, int lo, int hi, int nivel, double gx, double gy, double gz, double h) {
    int idx = nuevo_nodo(t, gx, gy, gz, h);
    if (hi - lo == 1) {
        if (e->nivel[lo] == NIVELES) { e->next[lo] = -1; t->nodo[idx].body = lo; return idx; }   /* partícula sola */
        if (e->nivel[lo] == nivel) {                                                            /* celda remota */
            Nodo *p = &t->nodo[idx];
            p->pseudo = 1; p->m = e->m[lo]; p->cx = e->x[lo]; p->cy = e->y[lo]; p->cz = e->z[lo];
            return idx;
        }
        /* celda remota más profunda: se continúa la cadena hasta su nivel */
    }
    if (nivel == NIVELES) {                                       /* varias partículas en la celda mínima */
        int cabeza = -1;
        for (int i = hi - 1; i >= lo; i--) { e->next[i] = cabeza; cabeza = i; }
        t->nodo[idx].body = cabeza;
        return idx;
    }
    int sh = 3 * (NIVELES - 1 - nivel), lim[9];
    lim[0] = lo; lim[8] = hi;
    for (int o = 1; o < 8; o++) {
        int a = lim[o - 1], b = hi;
        while (a < b) { int m = a + (b - a) / 2; if (((e->clave[m] >> sh) & 7) >= (uint64_t)o) b = m; else a = m + 1; }
        lim[o] = a;
    }
    t->nodo[idx].hoja = 0;
    double q = 0.5 * h;
    for (int o = 0; o < 8; o++) {
        if (lim[o + 1] == lim[o]) continue;
        int hijo = construir(t, e, lim[o], lim[o + 1], nivel + 1, gx + ((o & 1) ? q : -q),
                             gy + ((o & 2) ? q : -q), gz + ((o & 4) ? q : -q), q);
        t->nodo[idx].child[o] = hijo;
    }
    return idx;
}

static void masas(Arbol *t, int nodo, const Entradas *e) {
    Nodo *n = &t->nodo[nodo];
    if (n->pseudo) return;                                        /* ya viene calculada */
    double m = 0, cx = 0, cy = 0, cz = 0;
    if (n->hoja) {
        for (int j = n->body; j >= 0; j = e->next[j]) { m += e->m[j]; cx += e->m[j] * e->x[j]; cy += e->m[j] * e->y[j]; cz += e->m[j] * e->z[j]; }
    } else {
        for (int k = 0; k < 8; k++) {
            int c = n->child[k];
            if (c < 0) continue;
            masas(t, c, e);
            const Nodo *h = &t->nodo[c];
            m += h->m; cx += h->m * h->cx; cy += h->m * h->cy; cz += h->m * h->cz;
        }
    }
    n->m = m;
    if (m > 0) { n->cx = cx / m; n->cy = cy / m; n->cz = cz / m; }
}

static void armar(Arbol *t, Entradas *e, const Caja *c) {
    t->n = 0;
    if (e->n == 0) return;
    double h = 0.5 * c->cubo;
    construir(t, e, 0, e->n, 0, c->mn[0] + h, c->mn[1] + h, c->mn[2] + h, h);
    masas(t, 0, e);
}

static inline void interaccion(double dx, double dy, double dz, double mj, double eps2, double *ax, double *ay, double *az) {
    double r2 = dx * dx + dy * dy + dz * dz + eps2;
    double inv = 1.0 / sqrt(r2);
    double f = G * mj * inv * inv * inv;
    *ax += f * dx; *ay += f * dy; *az += f * dz;
}

/* Fuerza sobre la entrada i (partícula propia). Igual que en la versión secuencial. */
static long fuerza(const Arbol *t, const Entradas *e, int i, double theta, double eps2,
                   double *a, long *pseudo_abiertas) {
    double xi = e->x[i], yi = e->y[i], zi = e->z[i], th2 = theta * theta, fx = 0, fy = 0, fz = 0;
    int pila[PILA_MAX], sp = 0;
    long visitados = 0;
    pila[sp++] = 0;
    while (sp > 0) {
        const Nodo *n = &t->nodo[pila[--sp]];
        visitados++;
        if (n->m <= 0) continue;
        if (n->hoja && !n->pseudo) {
            for (int j = n->body; j >= 0; j = e->next[j])
                if (j != i) interaccion(e->x[j] - xi, e->y[j] - yi, e->z[j] - zi, e->m[j], eps2, &fx, &fy, &fz);
            continue;
        }
        double dx = n->cx - xi, dy = n->cy - yi, dz = n->cz - zi, d2 = dx * dx + dy * dy + dz * dz, lado = 2.0 * n->h;
        int contiene = fabs(xi - n->gx) <= n->h && fabs(yi - n->gy) <= n->h && fabs(zi - n->gz) <= n->h;
        if (!contiene && lado * lado < th2 * d2) {
            interaccion(dx, dy, dz, n->m, eps2, &fx, &fy, &fz);
        } else if (n->pseudo) {                  /* no debería ocurrir: el emisor garantizó que se aceptaba */
            (*pseudo_abiertas)++;
            interaccion(dx, dy, dz, n->m, eps2, &fx, &fy, &fz);
        } else {
            for (int k = 0; k < 8; k++) if (n->child[k] >= 0) pila[sp++] = n->child[k];
        }
    }
    a[0] = fx; a[1] = fy; a[2] = fz;
    return visitados;
}

/* ----------------------------------------------------- árbol esencial (LET) */

typedef struct { Item *v; int n, cap; } Lista;

static void agregar(Lista *l, uint64_t clave, double x, double y, double z, double m, int nivel) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 256;
        l->v = realloc(l->v, (size_t)l->cap * sizeof(Item));
        if (!l->v) { fprintf(stderr, "[%d] sin memoria\n", rango); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    Item it = {clave, x, y, z, m, nivel, 0};
    l->v[l->n++] = it;
}

/* Recorre el árbol LOCAL y añade a la lista lo que necesita el proceso cuya caja es [qmn,qmx].
 * [ini, fin) es el rango de claves del emisor. 'prefijo' es la primera clave de la celda. */
static void exportar(const Arbol *t, const Entradas *e, int nodo, int nivel, uint64_t prefijo,
                     uint64_t ini, uint64_t fin, const double *qmn, const double *qmx, double theta, Lista *l) {
    const Nodo *n = &t->nodo[nodo];
    if (n->hoja) {
        for (int j = n->body; j >= 0; j = e->next[j]) agregar(l, e->clave[j], e->x[j], e->y[j], e->z[j], e->m[j], NIVELES);
        return;
    }
    uint64_t ancho = (uint64_t)1 << (3 * (NIVELES - nivel));          /* claves que cubre la celda */
    int completa = prefijo >= ini && prefijo + ancho <= fin;
    if (completa) {
        const double g[3] = {n->gx, n->gy, n->gz}, c[3] = {n->cx, n->cy, n->cz};
        double hm = n->h * (1.0 + 1e-12), d2 = 0;
        int solapa = 1;
        for (int k = 0; k < 3; k++) {
            if (g[k] - hm > qmx[k] || g[k] + hm < qmn[k]) solapa = 0;
            double d = c[k] < qmn[k] ? qmn[k] - c[k] : (c[k] > qmx[k] ? c[k] - qmx[k] : 0.0);
            d2 += d * d;                                              /* distancia MÍNIMA a la caja de q */
        }
        double lado = 2.0 * n->h;
        if (!solapa && lado * lado < theta * theta * d2) { agregar(l, prefijo, n->cx, n->cy, n->cz, n->m, nivel); return; }
    }
    int sh = 3 * (NIVELES - 1 - nivel);
    for (int o = 0; o < 8; o++)
        if (n->child[o] >= 0)
            exportar(t, e, n->child[o], nivel + 1, prefijo | ((uint64_t)o << sh), ini, fin, qmn, qmx, theta, l);
}

/* Pasos 3 y 4: LET, árbol combinado y fuerzas sobre las partículas propias. */
static void fuerzas(Part *v, int n, const uint64_t *S, const Caja *c, const Config *cfg, double *acc, Metricas *mt) {
    double t0 = MPI_Wtime();
    Entradas loc = nuevas_entradas(n);
    for (int i = 0; i < n; i++) { loc.clave[i] = v[i].clave; loc.nivel[i] = NIVELES; loc.x[i] = v[i].x; loc.y[i] = v[i].y; loc.z[i] = v[i].z; loc.m[i] = v[i].m; }
    Arbol tl = {NULL, 0, 0};
    armar(&tl, &loc, c);
    double caja[7] = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY, (double)n};
    for (int i = 0; i < n; i++) {
        const double p[3] = {v[i].x, v[i].y, v[i].z};
        for (int k = 0; k < 3; k++) { if (p[k] < caja[k]) caja[k] = p[k]; if (p[k] > caja[3 + k]) caja[3 + k] = p[k]; }
    }
    double *cajas = reservar((size_t)7 * P * sizeof(double));
    MPI_Allgather(caja, 7, MPI_DOUBLE, cajas, 7, MPI_DOUBLE, MPI_COMM_WORLD);
    Lista todo = {NULL, 0, 0};
    int *cuenta = reservar(P * sizeof(int));
    for (int q = 0; q < P; q++) {
        int antes = todo.n;
        if (q != rango && n > 0 && cajas[7 * q + 6] > 0) {
            if (cfg->replicado)
                for (int i = 0; i < n; i++) agregar(&todo, loc.clave[i], loc.x[i], loc.y[i], loc.z[i], loc.m[i], NIVELES);
            else
                exportar(&tl, &loc, 0, 0, 0, S[rango], S[rango + 1], &cajas[7 * q], &cajas[7 * q + 3], cfg->theta, &todo);
        }
        cuenta[q] = todo.n - antes;
    }
    mt->bytes_let += (double)todo.n * sizeof(Item);
    int nimp;
    Item *imp = intercambiar(todo.v, cuenta, T_ITEM, sizeof(Item), &nimp);
    double t1 = MPI_Wtime();

    /* árbol combinado: partículas propias + lo recibido, ordenado por clave */
    int total = n + nimp;
    uint64_t *k = reservar(total * sizeof(uint64_t));
    int *idx = reservar(total * sizeof(int)), *pos = reservar(n * sizeof(int));
    for (int i = 0; i < n; i++) k[i] = v[i].clave;
    for (int i = 0; i < nimp; i++) k[n + i] = imp[i].clave;
    orden_por_clave(k, idx, total);
    Entradas e = nuevas_entradas(total);
    for (int a = 0; a < total; a++) {
        int j = idx[a];
        if (j < n) {
            e.clave[a] = v[j].clave; e.nivel[a] = NIVELES; e.x[a] = v[j].x; e.y[a] = v[j].y; e.z[a] = v[j].z; e.m[a] = v[j].m;
            pos[j] = a;
        } else {
            const Item *it = &imp[j - n];
            e.clave[a] = it->clave; e.nivel[a] = it->nivel; e.x[a] = it->x; e.y[a] = it->y; e.z[a] = it->z; e.m[a] = it->m;
        }
    }
    Arbol t = {NULL, 0, 0};
    armar(&t, &e, c);
    double t2 = MPI_Wtime();

    double eps2 = cfg->eps * cfg->eps, visitas = 0;
    for (int i = 0; i < n; i++) {
        v[i].trabajo = (double)fuerza(&t, &e, pos[i], cfg->theta, eps2, &acc[3 * i], &mt->pseudo_abiertas);
        visitas += v[i].trabajo;
    }
    double t3 = MPI_Wtime();
    if (cfg->por_tiempo && visitas > 0) {   /* segundos por nodo EN ESTE proceso: corrige caché o núcleos más lentos */
        double seg = (t3 - t2) / visitas;
        for (int i = 0; i < n; i++) v[i].trabajo *= seg;
    }

    mt->let += t1 - t0; mt->arbol += t2 - t1; mt->fuerzas += t3 - t2; mt->evaluaciones++;
    liberar_entradas(&loc); liberar_entradas(&e);
    free(tl.nodo); free(t.nodo); free(cajas); free(todo.v); free(cuenta); free(imp); free(k); free(idx); free(pos);
}

/* Un cálculo completo de fuerzas: caja, reparto, LET, árbol y recorrido. acc se redimensiona. */
static void evaluar(Part **v, int *n, double **acc, const Config *cfg, Metricas *mt) {
    uint64_t *S = reservar((P + 1) * sizeof(uint64_t));
    double te = MPI_Wtime();
    MPI_Barrier(MPI_COMM_WORLD);                  /* separa la ESPERA a los rezagados del trabajo del reparto */
    double t0 = MPI_Wtime();
    mt->espera += t0 - te;
    Caja c = caja_global(*v, *n);
    repartir(v, n, &c, S, cfg, mt);
    mt->part += MPI_Wtime() - t0;
    free(*acc);
    *acc = reservar((size_t)3 * *n * sizeof(double));
    fuerzas(*v, *n, S, &c, cfg, *acc, mt);
    free(S);
}

/* ------------------------------------------------------ entrada y salida */

/* El proceso 0 lee el archivo y reparte bloques iguales; el primer reparto de Morton los reubica. */
static Part *cargar(const char *ruta, int *nlocal, int *N) {
    Part *todo = NULL;
    int n = 0;
    if (rango == 0) {
        FILE *f = fopen(ruta, "r");
        if (!f) { perror(ruta); n = -1; }
        else {
            int cap = 1024;
            todo = reservar(cap * sizeof(Part));
            char linea[512];
            while (fgets(linea, sizeof linea, f)) {
                const char *p = linea;
                while (*p == ' ' || *p == '\t') p++;
                if (*p == '\n' || *p == '\0' || *p == '#') continue;
                Part q;
                if (sscanf(linea, "%lf %lf %lf %lf %lf %lf %lf", &q.x, &q.y, &q.z, &q.vx, &q.vy, &q.vz, &q.m) != 7) {
                    fprintf(stderr, "%s: fila %d no tiene 7 columnas\n", ruta, n + 1); n = -1; break;
                }
                q.trabajo = 1; q.clave = 0; q.id = n;
                if (n == cap) { cap *= 2; todo = realloc(todo, (size_t)cap * sizeof(Part)); }
                todo[n++] = q;
            }
            fclose(f);
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n < 2) { MPI_Finalize(); exit(1); }
    int *cu = reservar(P * sizeof(int)), *de = reservar(P * sizeof(int));
    for (int q = 0; q < P; q++) { de[q] = (int)((long)n * q / P); cu[q] = (int)((long)n * (q + 1) / P) - de[q]; }
    Part *v = reservar(cu[rango] * sizeof(Part));
    MPI_Scatterv(todo, cu, de, T_PART, v, cu[rango], T_PART, 0, MPI_COMM_WORLD);   /* Scatterv: N no divisible */
    *nlocal = cu[rango]; *N = n;
    free(cu); free(de); free(todo);
    return v;
}

/* Reúne todas las partículas (en el orden que sea) en todos los procesos. Solo para energía,
 * verificación y salida: la simulación nunca replica. */
static Part *reunir_todas(const Part *v, int n, int N) {
    int *cu = reservar(P * sizeof(int)), *de = reservar(P * sizeof(int));
    MPI_Allgather(&n, 1, MPI_INT, cu, 1, MPI_INT, MPI_COMM_WORLD);
    for (int q = 0, a = 0; q < P; q++) { de[q] = a; a += cu[q]; }
    Part *t = reservar(N * sizeof(Part));
    MPI_Allgatherv(v, n, T_PART, t, cu, de, T_PART, MPI_COMM_WORLD);
    free(cu); free(de);
    return t;
}

static double energia_total(const Part *v, int n, int N, double eps) {
    Part *t = reunir_todas(v, n, N);
    double loc = 0, eps2 = eps * eps, tot;
    for (int i = 0; i < n; i++) {
        loc += 0.5 * v[i].m * (v[i].vx * v[i].vx + v[i].vy * v[i].vy + v[i].vz * v[i].vz);
        double u = 0;
        for (int j = 0; j < N; j++) {
            if (t[j].id == v[i].id) continue;
            double dx = t[j].x - v[i].x, dy = t[j].y - v[i].y, dz = t[j].z - v[i].z;
            u -= G * v[i].m * t[j].m / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        loc += 0.5 * u;                                 /* cada par se cuenta desde sus dos extremos */
    }
    free(t);
    MPI_Allreduce(&loc, &tot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return tot;
}

static void guardar(const char *ruta, const Part *v, int n, int N) {
    Part *t = reunir_todas(v, n, N);
    if (rango == 0) {
        int *pos = reservar(N * sizeof(int));
        for (int i = 0; i < N; i++) pos[t[i].id] = i;
        FILE *f = fopen(ruta, "w");
        if (!f) perror(ruta);
        else {
            for (int k = 0; k < N; k++) {
                const Part *p = &t[pos[k]];
                fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", p->x, p->y, p->z, p->vx, p->vy, p->vz, p->m);
            }
            fclose(f);
        }
        free(pos);
    }
    free(t);
}

/* ------------------------------------------------------- verificación */

static int verificar(Part **v, int *n, int N, Config cfg) {
    const double thetas[] = {0.0, 0.3, 0.5, 0.8};
    double *acc = NULL;
    int ok = 1;
    if (rango == 0) printf("N=%d  procesos=%d  eps=%g  comm=%s\n%6s %12s %12s %14s %16s\n", N, P, cfg.eps,
                           cfg.replicado ? "replicado" : "let", "theta", "err_global", "err_max", "MB enviados", "celdas sin abrir");
    for (int k = 0; k < 4; k++) {
        cfg.theta = thetas[k];
        Metricas mt = {0};
        evaluar(v, n, &acc, &cfg, &mt);
        Part *t = reunir_todas(*v, *n, N);
        double num = 0, den = 0, mx = 0, eps2 = cfg.eps * cfg.eps;
        for (int i = 0; i < *n; i++) {                  /* referencia: suma directa */
            double a[3] = {0, 0, 0};
            for (int j = 0; j < N; j++)
                if (t[j].id != (*v)[i].id)
                    interaccion(t[j].x - (*v)[i].x, t[j].y - (*v)[i].y, t[j].z - (*v)[i].z, t[j].m, eps2, &a[0], &a[1], &a[2]);
            double d2 = 0, r2 = 0;
            for (int c = 0; c < 3; c++) { d2 += (acc[3 * i + c] - a[c]) * (acc[3 * i + c] - a[c]); r2 += a[c] * a[c]; }
            num += d2; den += r2;
            if (r2 > 0 && sqrt(d2 / r2) > mx) mx = sqrt(d2 / r2);
        }
        free(t);
        double loc[3] = {num, den, mt.bytes_let}, glob[3], gmx;
        long ab;
        MPI_Allreduce(loc, glob, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&mx, &gmx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&mt.pseudo_abiertas, &ab, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
        double err = glob[1] > 0 ? sqrt(glob[0] / glob[1]) : 0;
        if (rango == 0) printf("%6.2f %12.3e %12.3e %14.3f %16ld\n", thetas[k], err, gmx, glob[2] / 1e6, ab);
        if ((thetas[k] == 0.0 && err > 1e-9) || ab != 0) ok = 0;
    }
    if (rango == 0) printf("theta=0 coincide con la suma directa y ninguna celda remota hubo que abrirla: %s\n", ok ? "SI" : "NO  <-- hay un error");
    free(acc);
    return ok;
}

/* ------------------------------------------------------------ programa */

static void uso(void) {
    if (rango == 0) fprintf(stderr,
        "Uso: mpiexec -n P ./nbody_mpi simular|verificar datos.txt [opciones]\n"
        "  --theta T (0.5)  --eps E (0.05)  --dt DT (0.001)  --pasos P (100)\n"
        "  --salida F       --energia si|no|auto (auto)\n"
        "  --comm let|replicado   (let)       --balance tiempo|costo|cantidad (tiempo)\n"
        "  --bits B   bits por ronda al buscar los cortes (8; 1 = biseccion)\n");
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rango);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Type_contiguous((int)sizeof(Part), MPI_BYTE, &T_PART); MPI_Type_commit(&T_PART);
    MPI_Type_contiguous((int)sizeof(Item), MPI_BYTE, &T_ITEM); MPI_Type_commit(&T_ITEM);

    Config cfg = {0.5, 0.05, 0, 1, 1, 8};       /* por defecto: reparto por TIEMPO medido */
    double dt = 0.001;
    int pasos = 100, mal = argc < 3;
    const char *salida = NULL, *en = "auto";
    for (int a = 3; !mal && a < argc; a += 2) {
        if (a + 1 >= argc) { mal = 1; break; }
        const char *o = argv[a], *w = argv[a + 1];
        if (!strcmp(o, "--theta")) cfg.theta = atof(w);
        else if (!strcmp(o, "--eps")) cfg.eps = atof(w);
        else if (!strcmp(o, "--dt")) dt = atof(w);
        else if (!strcmp(o, "--pasos")) pasos = atoi(w);
        else if (!strcmp(o, "--salida")) salida = w;
        else if (!strcmp(o, "--energia")) en = w;
        else if (!strcmp(o, "--comm")) { cfg.replicado = !strcmp(w, "replicado"); mal = !cfg.replicado && strcmp(w, "let"); }
        else if (!strcmp(o, "--balance")) {
            cfg.por_tiempo = !strcmp(w, "tiempo");
            cfg.por_costo = cfg.por_tiempo || !strcmp(w, "costo");
            mal = !cfg.por_costo && strcmp(w, "cantidad");
        }
        else if (!strcmp(o, "--bits")) { cfg.bits = atoi(w); mal = cfg.bits < 1 || cfg.bits > 12; }
        else mal = 1;
    }
    if (mal || cfg.eps <= 0 || (strcmp(argv[1], "simular") && strcmp(argv[1], "verificar"))) { uso(); MPI_Finalize(); return 2; }

    int n, N;
    Part *v = cargar(argv[2], &n, &N);
    if (!strcmp(argv[1], "verificar")) {
        int ok = verificar(&v, &n, N, cfg);
        free(v); MPI_Finalize();
        return ok ? 0 : 1;
    }

    int calc_e = !strcmp(en, "si") || (!strcmp(en, "auto") && N <= 30000);
    double E0 = calc_e ? energia_total(v, n, N, cfg.eps) : 0;
    double *acc = NULL;
    Metricas mt = {0};
    MPI_Barrier(MPI_COMM_WORLD);
    double inicio = MPI_Wtime();
    evaluar(&v, &n, &acc, &cfg, &mt);
    for (int p = 0; p < pasos; p++) {
        double a = MPI_Wtime();
        for (int i = 0; i < n; i++) { v[i].vx += 0.5 * dt * acc[3 * i]; v[i].vy += 0.5 * dt * acc[3 * i + 1]; v[i].vz += 0.5 * dt * acc[3 * i + 2]; }
        for (int i = 0; i < n; i++) { v[i].x += dt * v[i].vx; v[i].y += dt * v[i].vy; v[i].z += dt * v[i].vz; }
        mt.integ += MPI_Wtime() - a;
        evaluar(&v, &n, &acc, &cfg, &mt);              /* las partículas pueden cambiar de proceso */
        a = MPI_Wtime();
        for (int i = 0; i < n; i++) { v[i].vx += 0.5 * dt * acc[3 * i]; v[i].vy += 0.5 * dt * acc[3 * i + 1]; v[i].vz += 0.5 * dt * acc[3 * i + 2]; }
        mt.integ += MPI_Wtime() - a;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    double total = MPI_Wtime() - inicio;
    double E1 = calc_e ? energia_total(v, n, N, cfg.eps) : 0;

    /* cada fase: el proceso más lento; en fuerzas además la media (desbalance) */
    double loc[7] = {mt.part, mt.let, mt.arbol, mt.fuerzas, mt.integ, mt.espera, mt.cortes}, mx[7], suma[7];
    MPI_Reduce(loc, mx, 7, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(loc, suma, 7, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    double b[2] = {mt.bytes_let, mt.bytes_part}, gb[2];
    MPI_Reduce(b, gb, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    long ab;
    MPI_Reduce(&mt.pseudo_abiertas, &ab, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    int nmin, nmax;
    MPI_Reduce(&n, &nmin, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&n, &nmax, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rango == 0) {
        double media = suma[3] / P, desb = media > 0 ? mx[3] / media : 1;
        double mbl = gb[0] / 1e6 / mt.evaluaciones, mbr = (double)(P - 1) * N * sizeof(Item) / 1e6;
        double drift = calc_e ? fabs((E1 - E0) / E0) : 0;
        printf("modo=mpi N=%d theta=%g eps=%g dt=%g pasos=%d procesos=%d comm=%s balance=%s\n", N, cfg.theta, cfg.eps, dt, pasos,
               P, cfg.replicado ? "replicado" : "let", cfg.por_tiempo ? "tiempo" : cfg.por_costo ? "costo" : "cantidad");
        printf("tiempo total      %9.3f s\n", total);
        printf("  (maximo entre procesos)\n");
        printf("  espera (barrera)%9.3f s (%4.1f %%)   media=%.3f\n", mx[5], 100 * mx[5] / total, suma[5] / P);
        printf("  caja+reparto    %9.3f s (%4.1f %%)   de ello cortes=%.3f\n", mx[0], 100 * mx[0] / total, mx[6]);
        printf("  LET             %9.3f s (%4.1f %%)\n", mx[1], 100 * mx[1] / total);
        printf("  arbol combinado %9.3f s (%4.1f %%)\n", mx[2], 100 * mx[2] / total);
        printf("  fuerzas         %9.3f s (%4.1f %%)   media=%.3f  desbalance=%.3f\n", mx[3], 100 * mx[3] / total, media, desb);
        printf("  integracion     %9.3f s (%4.1f %%)\n", mx[4], 100 * mx[4] / total);
        printf("comunicacion por paso: LET %.3f MB (replicar todo serian %.3f MB); migracion de particulas %.4f MB\n",
               mbl, mbr, gb[1] / 1e6 / mt.evaluaciones);
        printf("particulas por proceso al final: min=%d max=%d   celdas remotas que habria que abrir: %ld\n", nmin, nmax, ab);
        if (calc_e) printf("energia: E0=%.9e  E1=%.9e  deriva relativa=%.3e\n", E0, E1, drift);
        printf("RESUMEN,mpi,%d,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3e,%d,%.4f,%.4f,%s,%s,%.6f,%.6f\n", N, cfg.theta, pasos, total, mx[0], mx[1],
               mx[2], mx[3], mx[4], drift, P, desb, mbl, cfg.replicado ? "replicado" : "let", cfg.por_tiempo ? "tiempo" : cfg.por_costo ? "costo" : "cantidad",
               mx[5], mx[6]);
    }
    if (salida) guardar(salida, v, n, N);
    free(v); free(acc);
    MPI_Type_free(&T_PART); MPI_Type_free(&T_ITEM);
    MPI_Finalize();
    return 0;
}
