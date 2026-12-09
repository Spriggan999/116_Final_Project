#include <wasm_simd128.h>
static const int LQ = 116;
template <int LD, int R> static inline void dotRq(const double* a, const double* b, int q, double* o) {
#ifdef __wasm_simd128__
    v128_t s[R]; for (int t = 0; t < R; t++) s[t] = wasm_f64x2_splat(0.0);
    if (q & 1) {
        const v128_t b0 = wasm_v128_load(b), b1 = wasm_v128_load(b + 2);
        for (int t = 0; t < R; t++) s[t] = wasm_f64x2_add(wasm_f64x2_mul(wasm_v128_load(a + t * LD), b0), wasm_f64x2_mul(wasm_v128_load(a + t * LD + 2), b1));
        a += 4; b += 4;
    }
    for (int m = q >> 1; m > 0; m--, a += 8, b += 8) {
        const v128_t b0 = wasm_v128_load(b), b1 = wasm_v128_load(b + 2), b2 = wasm_v128_load(b + 4), b3 = wasm_v128_load(b + 6);
        for (int t = 0; t < R; t++) {
            v128_t x = s[t];
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(a + t * LD), b0));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(a + t * LD + 2), b1));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(a + t * LD + 4), b2));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(a + t * LD + 6), b3));
            s[t] = x;
        }
    }
    for (int t = 0; t < R; t++) o[t] = wasm_f64x2_extract_lane(s[t], 0) + wasm_f64x2_extract_lane(s[t], 1);
#else
    double e[R], od[R]; for (int t = 0; t < R; t++) e[t] = od[t] = 0;
    if (q & 1) { for (int t = 0; t < R; t++) { e[t] = a[t * LD] * b[0] + a[t * LD + 2] * b[2]; od[t] = a[t * LD + 1] * b[1] + a[t * LD + 3] * b[3]; } a += 4; b += 4; }
    for (int m = q >> 1; m > 0; m--, a += 8, b += 8)
        for (int t = 0; t < R; t++) for (int c = 0; c < 8; c += 2) { e[t] += a[t * LD + c] * b[c]; od[t] += a[t * LD + c + 1] * b[c + 1]; }
    for (int t = 0; t < R; t++) o[t] = e[t] + od[t];
#endif
}
template <int R> static inline void skf_rows(double* Ai, const double* Aj, int j, int k0, int q, double id) {
    double o[R]; dotRq<LQ, R>(Ai + k0, Aj + k0, q, o);
    for (int t = 0; t < R; t++) Ai[t * LQ + j] = (Ai[t * LQ + j] - o[t]) * id;
}
extern "C" __attribute__((noinline)) void g4(double* Ai, const double* Aj, int j, int k0, int q, double id) { skf_rows<4>(Ai, Aj, j, k0, q, id); }
