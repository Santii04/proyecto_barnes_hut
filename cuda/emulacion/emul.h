/* Emulación mínima de CUDA y Thrust para ejecutar nbody_cuda.cu en CPU con g++.
 * Sirve para validar la LÓGICA (índices, árbol, fuerzas, integración). NO detecta carreras (los
 * "hilos" corren uno tras otro) ni reproduce el voto de warp (__any_sync devuelve el propio valor),
 * ni mide rendimiento. */
#ifndef EMUL_H
#define EMUL_H
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <utility>
#include <vector>

#define __global__
#define __host__
#define __device__
struct dim3 { unsigned x, y, z; };
static dim3 blockIdx, threadIdx, blockDim;

#define LANZAR(kernel, bloques, hilos, ...)                                            \
    do {                                                                               \
        blockDim.x = (hilos);                                                          \
        for (unsigned b_ = 0; b_ < (unsigned)(bloques); b_++)                          \
            for (unsigned h_ = 0; h_ < (unsigned)(hilos); h_++) {                      \
                blockIdx.x = b_; threadIdx.x = h_;                                     \
                kernel(__VA_ARGS__);                                                   \
            }                                                                          \
    } while (0)

static inline bool __any_sync(unsigned, bool v) { return v; }

typedef int cudaError_t;
#define cudaSuccess 0
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static inline const char *cudaGetErrorString(cudaError_t) { return "error emulado"; }
template <class T> static cudaError_t cudaMalloc(T **p, size_t n) { *p = (T *)calloc(n, 1); return *p ? 0 : 1; }
static inline cudaError_t cudaFree(void *p) { free(p); return 0; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
static inline cudaError_t cudaGetLastError() { return 0; }
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
typedef std::chrono::steady_clock::time_point *cudaEvent_t;
static inline cudaError_t cudaEventCreate(cudaEvent_t *e) { *e = new std::chrono::steady_clock::time_point(); return 0; }
static inline cudaError_t cudaEventRecord(cudaEvent_t e) { *e = std::chrono::steady_clock::now(); return 0; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
static inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(*b - *a).count(); return 0;
}

namespace thrust {
template <class T> using device_ptr = T *;
template <class T> T *device_pointer_cast(T *p) { return p; }
template <class T> std::pair<T *, T *> minmax_element(T *a, T *b) { auto r = std::minmax_element(a, b); return {r.first, r.second}; }
template <class K, class V> void stable_sort_by_key(K *a, K *b, V *v) {
    size_t n = b - a;
    std::vector<size_t> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](size_t i, size_t j) { return a[i] < a[j]; });
    std::vector<K> k(a, b);
    std::vector<V> w(v, v + n);
    for (size_t i = 0; i < n; i++) { a[i] = k[o[i]]; v[i] = w[o[i]]; }
}
template <class T> void exclusive_scan(T *a, T *b, T *d) { T s = 0; for (; a != b; ++a, ++d) { T x = *a; *d = s; s += x; } }
template <class T> T reduce(T *a, T *b, T ini) { return std::accumulate(a, b, ini); }
}  // namespace thrust
#endif
