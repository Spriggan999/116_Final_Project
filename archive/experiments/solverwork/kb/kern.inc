#define MEM_OWN 1
#if MEM_OWN && defined(__wasm_simd128__) && !defined(__wasm_bulk_memory__)
// memset / memcpy / memmove as v128 loops: the sandbox charges bulk memory ops about one fuel per byte, these cost about
// a quarter of that (build with -mno-bulk-memory so that the compiler calls these instead of emitting memory.fill/copy)
extern "C" __attribute__((no_builtin)) void* memset(void* d, int c, size_t n) {
    unsigned char* p = (unsigned char*)d; const v128_t v = wasm_i8x16_splat((int8_t)c);
    for (; n >= 64; n -= 64, p += 64) { wasm_v128_store(p, v); wasm_v128_store(p + 16, v); wasm_v128_store(p + 32, v); wasm_v128_store(p + 48, v); }
    for (; n >= 16; n -= 16, p += 16) wasm_v128_store(p, v);
    for (; n >= 8; n -= 8, p += 8) wasm_v128_store64_lane(p, v, 0);
    for (; n > 0; n--) *p++ = (unsigned char)c;
    return d;
}
extern "C" __attribute__((no_builtin)) void* memcpy(void* __restrict d, const void* __restrict s, size_t n) {
    unsigned char* p = (unsigned char*)d; const unsigned char* q = (const unsigned char*)s;
    for (; n >= 64; n -= 64, p += 64, q += 64) {
        const v128_t a = wasm_v128_load(q), b = wasm_v128_load(q + 16), c = wasm_v128_load(q + 32), e = wasm_v128_load(q + 48);
        wasm_v128_store(p, a); wasm_v128_store(p + 16, b); wasm_v128_store(p + 32, c); wasm_v128_store(p + 48, e);
    }
    for (; n >= 16; n -= 16, p += 16, q += 16) wasm_v128_store(p, wasm_v128_load(q));
    for (; n >= 8; n -= 8, p += 8, q += 8) { uint64_t t; __builtin_memcpy_inline(&t, q, 8); __builtin_memcpy_inline(p, &t, 8); }
    for (; n > 0; n--) *p++ = *q++;
    return d;
}
extern "C" __attribute__((no_builtin)) void* memmove(void* d, const void* s, size_t n) {
    unsigned char* p = (unsigned char*)d; const unsigned char* q = (const unsigned char*)s;
    if (p == q || n == 0) return d;
    if (p < q || p >= q + n) {   // forward (16 bytes are loaded before they are stored: safe for p < q)
        for (; n >= 16; n -= 16, p += 16, q += 16) wasm_v128_store(p, wasm_v128_load(q));
        for (; n > 0; n--) *p++ = *q++;
    } else {                      // backward
        p += n; q += n;
        for (; n >= 16; n -= 16) { p -= 16; q -= 16; wasm_v128_store(p, wasm_v128_load(q)); }
        for (; n > 0; n--) *--p = *--q;
    }
    return d;
}
#endif
static inline double dotv(const double* a, const double* b, int n) {
    int k = 0;
#ifdef __wasm_simd128__
    v128_t s0 = wasm_f64x2_splat(0.0), s1 = s0;
    for (; k + 4 <= n; k += 4) {
        s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(a + k), wasm_v128_load(b + k)));
        s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(wasm_v128_load(a + k + 2), wasm_v128_load(b + k + 2)));
    }
    if (k + 2 <= n) { s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(a + k), wasm_v128_load(b + k))); k += 2; }
    double r = (wasm_f64x2_extract_lane(s0, 0) + wasm_f64x2_extract_lane(s1, 0)) + (wasm_f64x2_extract_lane(s0, 1) + wasm_f64x2_extract_lane(s1, 1));
#else
    double s00 = 0, s01 = 0, s10 = 0, s11 = 0;
    for (; k + 4 <= n; k += 4) { s00 = s00 + a[k] * b[k]; s01 = s01 + a[k + 1] * b[k + 1]; s10 = s10 + a[k + 2] * b[k + 2]; s11 = s11 + a[k + 3] * b[k + 3]; }
    if (k + 2 <= n) { s00 = s00 + a[k] * b[k]; s01 = s01 + a[k + 1] * b[k + 1]; k += 2; }
    double r = (s00 + s10) + (s01 + s11);
#endif
    for (; k < n; k++) r += a[k] * b[k];
    return r;
}
// four dot products of rows a, a+LD, a+2LD, a+3LD with b (each row: 2 partial sums, even/odd elements)
template <int LD> static inline void dot4s(const double* a, const double* b, int n, double* o) {
    int k = 0;
#ifdef __wasm_simd128__
    v128_t s0 = wasm_f64x2_splat(0.0), s1 = s0, s2 = s0, s3 = s0;
    for (; k + 4 <= n; k += 4) {
        const double* p = a + k; const double* q = b + k;
        const v128_t b0 = wasm_v128_load(q), b1 = wasm_v128_load(q + 2);
        s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(p), b0));
        s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(wasm_v128_load(p + LD), b0));
        s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(wasm_v128_load(p + 2 * LD), b0));
        s3 = wasm_f64x2_add(s3, wasm_f64x2_mul(wasm_v128_load(p + 3 * LD), b0));
        s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(p + 2), b1));
        s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(wasm_v128_load(p + LD + 2), b1));
        s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(wasm_v128_load(p + 2 * LD + 2), b1));
        s3 = wasm_f64x2_add(s3, wasm_f64x2_mul(wasm_v128_load(p + 3 * LD + 2), b1));
    }
    if (k + 2 <= n) {
        const double* p = a + k; const v128_t b0 = wasm_v128_load(b + k);
        s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(wasm_v128_load(p), b0));
        s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(wasm_v128_load(p + LD), b0));
        s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(wasm_v128_load(p + 2 * LD), b0));
        s3 = wasm_f64x2_add(s3, wasm_f64x2_mul(wasm_v128_load(p + 3 * LD), b0));
        k += 2;
    }
    double r[4] = {wasm_f64x2_extract_lane(s0, 0) + wasm_f64x2_extract_lane(s0, 1), wasm_f64x2_extract_lane(s1, 0) + wasm_f64x2_extract_lane(s1, 1),
                   wasm_f64x2_extract_lane(s2, 0) + wasm_f64x2_extract_lane(s2, 1), wasm_f64x2_extract_lane(s3, 0) + wasm_f64x2_extract_lane(s3, 1)};
#else
    double e[4] = {0, 0, 0, 0}, od[4] = {0, 0, 0, 0};
    for (; k + 2 <= n; k += 2) for (int t = 0; t < 4; t++) { e[t] = e[t] + a[t * LD + k] * b[k]; od[t] = od[t] + a[t * LD + k + 1] * b[k + 1]; }
    double r[4] = {e[0] + od[0], e[1] + od[1], e[2] + od[2], e[3] + od[3]};
#endif
    if (k < n) for (int t = 0; t < 4; t++) r[t] += a[t * LD + k] * b[k];
    for (int t = 0; t < 4; t++) o[t] = r[t];
}
#if defined(__wasm_simd128__) && CHOL8
// R rows (a, a+LD, ...) dot b: per row one f64x2 accumulator fed chunk by chunk in k order (the same sums as dot4s,
// bit-identical), eight elements per iteration with the chunk loads folded into constant offsets (fewer wasm instructions)
template <int LD, int R> static inline void dotRs(const double* a, const double* b, int n, double* o) {
    v128_t s[R]; for (int t = 0; t < R; t++) s[t] = wasm_f64x2_splat(0.0);
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        const double* p = a + k; const double* q = b + k;
        const v128_t b0 = wasm_v128_load(q), b1 = wasm_v128_load(q + 2), b2 = wasm_v128_load(q + 4), b3 = wasm_v128_load(q + 6);
        for (int t = 0; t < R; t++) {
            v128_t x = s[t];
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(p + t * LD), b0));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(p + t * LD + 2), b1));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(p + t * LD + 4), b2));
            x = wasm_f64x2_add(x, wasm_f64x2_mul(wasm_v128_load(p + t * LD + 6), b3));
            s[t] = x;
        }
    }
    for (; k + 2 <= n; k += 2) {
        const v128_t b0 = wasm_v128_load(b + k);
        for (int t = 0; t < R; t++) s[t] = wasm_f64x2_add(s[t], wasm_f64x2_mul(wasm_v128_load(a + t * LD + k), b0));
    }
    for (int t = 0; t < R; t++) { double r = wasm_f64x2_extract_lane(s[t], 0) + wasm_f64x2_extract_lane(s[t], 1); if (k < n) r += a[t * LD + k] * b[k]; o[t] = r; }
}
#endif
// dense Cholesky with row stride LD, 4 rows per column pass
template <int LD> static bool chol4r(double* A, int n, int j0, int j1) {   // columns j0..j1-1 (left-looking: needs columns < j0 done)
    for (int j = j0; j < j1; j++) {
        double* Aj = A + j * LD;
        const double d0 = Aj[j] - dotv(Aj, Aj, j);
        if (!(d0 > 1e-300)) return false;
        const double d = std::sqrt(d0); Aj[j] = d; const double id = 1.0 / d;
        int i = j + 1;
#if defined(__wasm_simd128__) && CHOL8
        for (; i + 8 <= n; i += 8) { double o[8]; double* Ai = A + i * LD; dotRs<LD, 8>(Ai, Aj, j, o); for (int t = 0; t < 8; t++) Ai[t * LD + j] = (Ai[t * LD + j] - o[t]) * id; }
        for (; i + 4 <= n; i += 4) { double o[4]; double* Ai = A + i * LD; dotRs<LD, 4>(Ai, Aj, j, o); for (int t = 0; t < 4; t++) Ai[t * LD + j] = (Ai[t * LD + j] - o[t]) * id; }
#endif
        for (; i + 4 <= n; i += 4) { double o[4]; double* Ai = A + i * LD; dot4s<LD>(Ai, Aj, j, o); for (int t = 0; t < 4; t++) Ai[t * LD + j] = (Ai[t * LD + j] - o[t]) * id; }
        for (; i < n; i++) { double* Ai = A + i * LD; Ai[j] = (Ai[j] - dotv(Ai, Aj, j)) * id; }
    }
    return true;
}
template <int LD> static bool chol4(double* A, int n) { return chol4r<LD>(A, n, 0, n); }
// dense Cholesky (lower, in place, row stride ld); false if not positive definite
static bool chol(double* A, int n, int ld) {
    for (int j = 0; j < n; j++) {
        double* Aj = A + j * ld;
        const double d0 = Aj[j] - dotv(Aj, Aj, j);
        if (!(d0 > 1e-300)) return false;
        const double d = std::sqrt(d0); Aj[j] = d; const double id = 1.0 / d;
        for (int i = j + 1; i < n; i++) { double* Ai = A + i * ld; Ai[j] = (Ai[j] - dotv(Ai, Aj, j)) * id; }
    }
    return true;
}
// single-precision dot product, 8 partial sums (two f32x4 accumulators); same order on the host
static inline float dotf(const float* a, const float* b, int n) {
    int k = 0;
#ifdef __wasm_simd128__
    v128_t s0 = wasm_f32x4_splat(0.0f), s1 = s0;
    for (; k + 8 <= n; k += 8) {
        s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a + k), wasm_v128_load(b + k)));
        s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(a + k + 4), wasm_v128_load(b + k + 4)));
    }
    float r = ((wasm_f32x4_extract_lane(s0, 0) + wasm_f32x4_extract_lane(s1, 0)) + (wasm_f32x4_extract_lane(s0, 1) + wasm_f32x4_extract_lane(s1, 1)))
            + ((wasm_f32x4_extract_lane(s0, 2) + wasm_f32x4_extract_lane(s1, 2)) + (wasm_f32x4_extract_lane(s0, 3) + wasm_f32x4_extract_lane(s1, 3)));
#else
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (; k + 8 <= n; k += 8) for (int l = 0; l < 8; l++) s[l] = s[l] + a[k + l] * b[k + l];
    float r = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
#endif
    for (; k < n; k++) r += a[k] * b[k];
    return r;
}
static void chol_solve(const double* L, int n, int ld, double* x) {   // x <- (L L^T)^-1 x
    for (int i = 0; i < n; i++) { const double* Li = L + i * ld; x[i] = (x[i] - dotv(Li, x, i)) / Li[i]; }
    for (int i = n - 1; i >= 0; i--) { double s = x[i]; for (int k = i + 1; k < n; k++) s -= L[k * ld + i] * x[k]; x[i] = s / L[i * ld + i]; }
}
#ifndef FREEZE_K
#define FREEZE_K 0               // >0 (test): the oldest FREEZE_K window frames are held fixed in the GN step
#endif
#ifndef SOLVE_FAST
#define SOLVE_FAST 0             // 1: the GN step's back substitution row-oriented (x[0..k) -= L[k][0..k) x[k], contiguous SIMD axpy)
#endif                           //    instead of a strided column walk (same maths, other summation order)
#if SOLVE_FAST
alignas(16) static double sf_x[256];
template <int LD> static void chol_solve_fast(const double* L, int n, double* xo) {
    double* x = sf_x; for (int i = 0; i < n; i++) x[i] = xo[i];   // aligned copy (pairs of x at even offsets)
    for (int i = 0; i < n; i++) { const double* Li = L + i * LD; x[i] = (x[i] - dotv(Li, x, i)) / Li[i]; }
    for (int k = n - 1; k >= 0; k--) {
        const double* Lk = L + k * LD; const double xk = (x[k] /= Lk[k]);
        int i = 0;
#ifdef __wasm_simd128__
        const v128_t X = wasm_f64x2_splat(xk);
        for (; i + 8 <= k; i += 8) {
            double* y = x + i; const double* l = Lk + i;
            wasm_v128_store(y, wasm_f64x2_sub(wasm_v128_load(y), wasm_f64x2_mul(wasm_v128_load(l), X)));
            wasm_v128_store(y + 2, wasm_f64x2_sub(wasm_v128_load(y + 2), wasm_f64x2_mul(wasm_v128_load(l + 2), X)));
            wasm_v128_store(y + 4, wasm_f64x2_sub(wasm_v128_load(y + 4), wasm_f64x2_mul(wasm_v128_load(l + 4), X)));
            wasm_v128_store(y + 6, wasm_f64x2_sub(wasm_v128_load(y + 6), wasm_f64x2_mul(wasm_v128_load(l + 6), X)));
        }
        for (; i + 2 <= k; i += 2) wasm_v128_store(x + i, wasm_f64x2_sub(wasm_v128_load(x + i), wasm_f64x2_mul(wasm_v128_load(Lk + i), X)));
#endif
        for (; i < k; i++) x[i] -= Lk[i] * xk;
    }
    for (int i = 0; i < n; i++) xo[i] = x[i];
}
#endif
#ifndef CHOL_MP
#define CHOL_MP 0                // 1 (PIPE_SCHED): mixed precision. The Jacobi-scaled system is factored in single precision (f32x4
#endif                           //   SIMD, about half the instructions of the double factor); the step is then solved in double by
                                 //   preconditioned conjugate gradients with that factor as the preconditioner (MP_IT iterations).
#ifndef MP_IT
#define MP_IT 3                  // CHOL_MP: PCG iterations (each: one symmetric matvec with H in double + one f32 preconditioner solve)
#endif
#ifndef MP_PIV
#define MP_PIV 1e-6f             // CHOL_MP: smallest pivot of the scaled f32 factor (unit diagonal); smaller pivots are raised to this
#endif                           //   (the preconditioner stays positive definite; PCG corrects the rest)
#if CHOL_MP
static const int LDF = (NX + 7) & ~7;                 // f32 row stride: rows 32-byte multiples, columns [n, LDF) stay zero
alignas(16) static float mp_L[NX * LDF + 8];           // scaled factor (lower), zero where not yet computed
alignas(16) static float mp_t[LDF + 8];
alignas(16) static double mp_D[NX + 2], mp_x[NX + 2], mp_r[NX + 2], mp_z[NX + 2], mp_p[NX + 2], mp_q[NX + 4];
static const double* mp_H = nullptr;
static long st_mppiv = 0;
// D = diag(H)^-1/2; the factor buffer is zeroed (the scaled entries of H are read when their column is factored)
static void mp_setup(const double* Hm, int n) {
    mp_H = Hm;
    for (int i = 0; i < n; i++) { const double d = Hm[i * NX + i]; mp_D[i] = d > 0 ? 1.0 / std::sqrt(d) : 1.0; }
#ifdef __wasm_simd128__
    const v128_t z = wasm_f32x4_splat(0.0f); float* p = mp_L; const int m = n * LDF;
    for (int k = 0; k < m; k += 8) { wasm_v128_store(p + k, z); wasm_v128_store(p + k + 4, z); }
#else
    for (int k = 0; k < n * LDF; k++) mp_L[k] = 0;
#endif
}
// R rows (a, a+LDF, ...) dot b over [0, n), n a multiple of 8: f32x4 accumulators
template <int R> static inline void dotRf(const float* a, const float* b, int n, float* o) {
#ifdef __wasm_simd128__
    v128_t s[R]; for (int t = 0; t < R; t++) s[t] = wasm_f32x4_splat(0.0f);
    for (int k = 0; k < n; k += 8) {
        const v128_t b0 = wasm_v128_load(b + k), b1 = wasm_v128_load(b + k + 4);
        for (int t = 0; t < R; t++) {
            v128_t x = s[t];
            x = wasm_f32x4_add(x, wasm_f32x4_mul(wasm_v128_load(a + t * LDF + k), b0));
            x = wasm_f32x4_add(x, wasm_f32x4_mul(wasm_v128_load(a + t * LDF + k + 4), b1));
            s[t] = x;
        }
    }
    for (int t = 0; t < R; t++) o[t] = (wasm_f32x4_extract_lane(s[t], 0) + wasm_f32x4_extract_lane(s[t], 1)) + (wasm_f32x4_extract_lane(s[t], 2) + wasm_f32x4_extract_lane(s[t], 3));
#else
    for (int t = 0; t < R; t++) { float r = 0; for (int k = 0; k < n; k++) r += a[t * LDF + k] * b[k]; o[t] = r; }
#endif
}
static void mp_col(int n, int j) {   // column j of the f32 factor (left-looking; dots over [0, j rounded up to 8): the rest is zero)
    float* Lj = mp_L + j * LDF; const int m = (j + 7) & ~7;
    const double* H = mp_H; const double Dj = mp_D[j];
    float d0; { float o[1]; dotRf<1>(Lj, Lj, m, o); d0 = (float)(H[j * NX + j] * Dj * Dj) - o[0]; }
    if (!(d0 > MP_PIV)) { d0 = MP_PIV; st_mppiv++; }
    const float d = std::sqrt(d0); const float id = 1.0f / d;
    int i = j + 1;
    for (; i + 8 <= n; i += 8) { float o[8]; float* Li = mp_L + i * LDF; dotRf<8>(Li, Lj, m, o);
        for (int t = 0; t < 8; t++) Li[t * LDF + j] = ((float)(H[(i + t) * NX + j] * (mp_D[i + t] * Dj)) - o[t]) * id; }
    for (; i + 4 <= n; i += 4) { float o[4]; float* Li = mp_L + i * LDF; dotRf<4>(Li, Lj, m, o);
        for (int t = 0; t < 4; t++) Li[t * LDF + j] = ((float)(H[(i + t) * NX + j] * (mp_D[i + t] * Dj)) - o[t]) * id; }
    for (; i < n; i++) { float o[1]; float* Li = mp_L + i * LDF; dotRf<1>(Li, Lj, m, o); Li[j] = ((float)(H[i * NX + j] * (mp_D[i] * Dj)) - o[0]) * id; }
    Lj[j] = d;   // the diagonal last (the dots above read Lj[j] = 0)
}
#ifndef MP_RL
#define MP_RL 1                  // CHOL_MP: 1 = right-looking factor in panels of 8 columns (rank-8 SIMD row updates, no reductions)
#endif
#if MP_RL
// Right-looking: mp_L holds the scaled H (lower), updated in place. Panel [j, j+w): its diagonal block is factored (scalar), then
// every later row i gets x_i = A[i][j..j+w) Lpp^-T (its factor entries; also stored transposed in mp_C) and the rank-w update
// A[i][j+w..i] -= sum_t x_i[t] C_t[j+w..i] (contiguous SIMD; chunks may run 3 past the diagonal into the unused upper part).
alignas(16) static float mp_C[8][LDF + 8];
static void mp_setup_rl(const double* Hm, int n) {   // f32 copy of H's lower triangle (Cholesky is invariant to diagonal scaling)
    mp_H = Hm;
    for (int i = 0; i < n; i++) {
        const double* h = Hm + i * NX; float* l = mp_L + i * LDF;
        int k = 0;
#ifdef __wasm_simd128__
        for (; k + 4 <= i + 1; k += 4)
            wasm_v128_store(l + k, wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(wasm_v128_load(h + k)), wasm_f32x4_demote_f64x2_zero(wasm_v128_load(h + k + 2)), 0, 1, 4, 5));
#endif
        for (; k <= i; k++) l[k] = (float)h[k];
    }
}
alignas(16) static float WT[8][8];   // Lpp^-1 of the current panel, by columns
static int mp_panel_begin(int n, int j) {   // factor the diagonal block of columns [j, j + w) and invert it; returns w
    const int w = n - j < 8 ? n - j : 8;
    float* A = mp_L;
    // diagonal block (scalar, left-looking inside the block)
    for (int c = 0; c < w; c++) {
        float* Ac = A + (j + c) * LDF + j;
        float s = Ac[c]; for (int u = 0; u < c; u++) s -= Ac[u] * Ac[u];
        { const float lo = MP_PIV * (float)mp_H[(j + c) * NX + j + c]; if (!(s > lo)) { s = lo > 0 ? lo : 1e-30f; st_mppiv++; } }
        const float d = std::sqrt(s); Ac[c] = d; const float id = 1.0f / d;
        for (int r = c + 1; r < w; r++) { float* Ar = A + (j + r) * LDF + j; float v = Ar[c]; for (int u = 0; u < c; u++) v -= Ar[u] * Ac[u]; Ar[c] = v * id; }
    }
    if (j + w >= n) return w;
    // Winv = Lpp^-1 (lower), by columns: WT[u][c] = Winv[c][u]
    for (int u = 0; u < 8; u++) {
        float y[8];
        for (int c = 0; c < 8; c++) {
            if (c < u) { y[c] = 0; continue; }
            const float* Ac = A + (j + c) * LDF + j; float s = c == u ? 1.0f : 0.0f; for (int q = u; q < c; q++) s -= Ac[q] * y[q]; y[c] = s / Ac[c];
        }
        for (int c = 0; c < 8; c++) WT[u][c] = y[c];
    }
    return w;
}
static void mp_panel_rows(int n, int j, int i0, int i1) {   // rows [i0, i1) (>= j + 8, increasing across calls) of panel j
    float* A = mp_L; const int k0 = j + 8; (void)n;
    float* C = &mp_C[0][0];
    const int CS = LDF + 8;
#ifdef __wasm_simd128__
    const v128_t W00 = wasm_v128_load(WT[0]), W01 = wasm_v128_load(WT[0] + 4), W10 = wasm_v128_load(WT[1]), W11 = wasm_v128_load(WT[1] + 4),
                 W20 = wasm_v128_load(WT[2]), W21 = wasm_v128_load(WT[2] + 4), W30 = wasm_v128_load(WT[3]), W31 = wasm_v128_load(WT[3] + 4),
                 W40 = wasm_v128_load(WT[4]), W41 = wasm_v128_load(WT[4] + 4), W50 = wasm_v128_load(WT[5]), W51 = wasm_v128_load(WT[5] + 4),
                 W60 = wasm_v128_load(WT[6]), W61 = wasm_v128_load(WT[6] + 4), W70 = wasm_v128_load(WT[7]), W71 = wasm_v128_load(WT[7] + 4);
    for (int i = i0; i < i1; i++) {
        float* Ai = A + i * LDF;
        const v128_t a0 = wasm_v128_load(Ai + j), a1 = wasm_v128_load(Ai + j + 4);
        v128_t x0, x1, s;
        s = wasm_i32x4_shuffle(a0, a0, 0, 0, 0, 0); x0 = wasm_f32x4_mul(s, W00); x1 = wasm_f32x4_mul(s, W01);
        s = wasm_i32x4_shuffle(a0, a0, 1, 1, 1, 1); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W10)); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W11));
        s = wasm_i32x4_shuffle(a0, a0, 2, 2, 2, 2); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W20)); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W21));
        s = wasm_i32x4_shuffle(a0, a0, 3, 3, 3, 3); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W30)); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W31));
        s = wasm_i32x4_shuffle(a1, a1, 0, 0, 0, 0); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W41)); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W40));
        s = wasm_i32x4_shuffle(a1, a1, 1, 1, 1, 1); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W51)); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W50));
        s = wasm_i32x4_shuffle(a1, a1, 2, 2, 2, 2); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W61)); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W60));
        s = wasm_i32x4_shuffle(a1, a1, 3, 3, 3, 3); x1 = wasm_f32x4_add(x1, wasm_f32x4_mul(s, W71)); x0 = wasm_f32x4_add(x0, wasm_f32x4_mul(s, W70));
        wasm_v128_store(Ai + j, x0); wasm_v128_store(Ai + j + 4, x1);
        C[i] = wasm_f32x4_extract_lane(x0, 0); C[CS + i] = wasm_f32x4_extract_lane(x0, 1); C[2 * CS + i] = wasm_f32x4_extract_lane(x0, 2); C[3 * CS + i] = wasm_f32x4_extract_lane(x0, 3);
        C[4 * CS + i] = wasm_f32x4_extract_lane(x1, 0); C[5 * CS + i] = wasm_f32x4_extract_lane(x1, 1); C[6 * CS + i] = wasm_f32x4_extract_lane(x1, 2); C[7 * CS + i] = wasm_f32x4_extract_lane(x1, 3);
        const v128_t s0 = wasm_i32x4_shuffle(x0, x0, 0, 0, 0, 0), s1 = wasm_i32x4_shuffle(x0, x0, 1, 1, 1, 1), s2 = wasm_i32x4_shuffle(x0, x0, 2, 2, 2, 2), s3 = wasm_i32x4_shuffle(x0, x0, 3, 3, 3, 3),
                     s4 = wasm_i32x4_shuffle(x1, x1, 0, 0, 0, 0), s5 = wasm_i32x4_shuffle(x1, x1, 1, 1, 1, 1), s6 = wasm_i32x4_shuffle(x1, x1, 2, 2, 2, 2), s7 = wasm_i32x4_shuffle(x1, x1, 3, 3, 3, 3);
        float* ap = Ai + k0; const float* cp = C + k0; float* const ae = Ai + i;
        for (; ap <= ae; ap += 4, cp += 4) {   // chunks may run up to 3 past the diagonal (unused upper part; C there is finite)
            v128_t a = wasm_v128_load(ap);
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s0, wasm_v128_load(cp)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s1, wasm_v128_load(cp + CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s2, wasm_v128_load(cp + 2 * CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s3, wasm_v128_load(cp + 3 * CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s4, wasm_v128_load(cp + 4 * CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s5, wasm_v128_load(cp + 5 * CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s6, wasm_v128_load(cp + 6 * CS)));
            a = wasm_f32x4_sub(a, wasm_f32x4_mul(s7, wasm_v128_load(cp + 7 * CS)));
            wasm_v128_store(ap, a);
        }
    }
#else
    for (int i = i0; i < i1; i++) {
        float* Ai = A + i * LDF; float x[8];
        for (int c = 0; c < 8; c++) { float s = 0; for (int u = 0; u < 8; u++) s += Ai[j + u] * WT[u][c]; x[c] = s; }
        for (int c = 0; c < 8; c++) { Ai[j + c] = x[c]; C[c * CS + i] = x[c]; }
        for (int k = k0; k <= i; k++) { float a = Ai[k]; for (int c = 0; c < 8; c++) a -= x[c] * C[c * CS + k]; Ai[k] = a; }
    }
#endif
}
static int mp_panel(int n, int j) { const int w = mp_panel_begin(n, j); if (j + w < n) mp_panel_rows(n, j, j + 8, n); return w; }
#endif
#if MP_RL
static void mp_prec(int n, const double* r, double* z) {   // z = (L L^T)^-1 r, f32 triangular solves in blocks of 8 rows
    float* t = mp_t; float* L = mp_L;
    for (int i = 0; i < n; i++) t[i] = (float)r[i];
    for (int i = n; i < LDF; i++) t[i] = 0;
    int i0 = 0;
    for (; i0 + 8 <= n; i0 += 8) {   // forward: the block's 8 dots over [0, i0) share the loads of t, then the 8 x 8 triangle
        float o[8]; dotRf<8>(L + i0 * LDF, t, i0, o);
        for (int q = 0; q < 8; q++) { const float* Li = L + (i0 + q) * LDF + i0; float s = t[i0 + q] - o[q]; for (int u = 0; u < q; u++) s -= Li[u] * t[i0 + u]; t[i0 + q] = s / Li[q]; }
    }
    for (int i = i0; i < n; i++) { const float* Li = L + i * LDF; float o[1]; dotRf<1>(Li, t, i0, o); float s = t[i] - o[0]; for (int u = i0; u < i; u++) s -= Li[u] * t[u]; t[i] = s / Li[i]; }
    for (int b = ((n - 1) >> 3) << 3; b >= 0; b -= 8) {   // backward: the block's triangle, then t[0..b) -= its rows x t (axpy)
        const int e = b + 8 < n ? b + 8 : n;
        for (int k = e - 1; k >= b; k--) { const float* Lk = L + k * LDF; const float tk = (t[k] /= Lk[k]); for (int q = b; q < k; q++) t[q] -= Lk[q] * tk; }
        if (b == 0) break;
        int q = 0;
#ifdef __wasm_simd128__
        if (e - b == 8) {
            const float* Lb = L + b * LDF;
            const v128_t T0 = wasm_f32x4_splat(t[b]), T1 = wasm_f32x4_splat(t[b + 1]), T2 = wasm_f32x4_splat(t[b + 2]), T3 = wasm_f32x4_splat(t[b + 3]),
                         T4 = wasm_f32x4_splat(t[b + 4]), T5 = wasm_f32x4_splat(t[b + 5]), T6 = wasm_f32x4_splat(t[b + 6]), T7 = wasm_f32x4_splat(t[b + 7]);
            for (; q < b; q += 4) {
                const float* lp = Lb + q; v128_t v = wasm_v128_load(t + q);
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T0, wasm_v128_load(lp)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T1, wasm_v128_load(lp + LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T2, wasm_v128_load(lp + 2 * LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T3, wasm_v128_load(lp + 3 * LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T4, wasm_v128_load(lp + 4 * LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T5, wasm_v128_load(lp + 5 * LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T6, wasm_v128_load(lp + 6 * LDF)));
                v = wasm_f32x4_sub(v, wasm_f32x4_mul(T7, wasm_v128_load(lp + 7 * LDF)));
                wasm_v128_store(t + q, v);
            }
        }
#endif
        if (q == 0) for (int k = b; k < e; k++) { const float* Lk = L + k * LDF; const float tk = t[k]; for (int u = 0; u < b; u++) t[u] -= Lk[u] * tk; }
    }
    for (int i = 0; i < n; i++) z[i] = (double)t[i];
}
static void mp_matvec(const double* Hm, int n, const double* x, double* y) {   // y = H x, H symmetric (lower triangle, stride NX)
    for (int i = 0; i < n + 2; i++) y[i] = 0;
    int i = 0;
#ifdef __wasm_simd128__
    for (; i + 4 <= n; i += 4) {   // rows i..i+3 together over columns [0, i), then their 4 x 4 diagonal block
        const double* h = Hm + i * NX;
        const v128_t X0 = wasm_f64x2_splat(x[i]), X1 = wasm_f64x2_splat(x[i + 1]), X2 = wasm_f64x2_splat(x[i + 2]), X3 = wasm_f64x2_splat(x[i + 3]);
        v128_t s0 = wasm_f64x2_splat(0.0), s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < i; k += 2) {
            const double* p = h + k; const v128_t xv = wasm_v128_load(x + k);
            const v128_t a0 = wasm_v128_load(p), a1 = wasm_v128_load(p + NX), a2 = wasm_v128_load(p + 2 * NX), a3 = wasm_v128_load(p + 3 * NX);
            s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(a0, xv)); s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(a1, xv));
            s2 = wasm_f64x2_add(s2, wasm_f64x2_mul(a2, xv)); s3 = wasm_f64x2_add(s3, wasm_f64x2_mul(a3, xv));
            wasm_v128_store(y + k, wasm_f64x2_add(wasm_v128_load(y + k), wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(a0, X0), wasm_f64x2_mul(a1, X1)), wasm_f64x2_add(wasm_f64x2_mul(a2, X2), wasm_f64x2_mul(a3, X3)))));
        }
        double sr[4] = {wasm_f64x2_extract_lane(s0, 0) + wasm_f64x2_extract_lane(s0, 1), wasm_f64x2_extract_lane(s1, 0) + wasm_f64x2_extract_lane(s1, 1),
                        wasm_f64x2_extract_lane(s2, 0) + wasm_f64x2_extract_lane(s2, 1), wasm_f64x2_extract_lane(s3, 0) + wasm_f64x2_extract_lane(s3, 1)};
        for (int r = 0; r < 4; r++) {
            const double* hr = h + r * NX + i; double s = sr[r] + hr[r] * x[i + r];
            for (int c = 0; c < r; c++) { s += hr[c] * x[i + c]; y[i + c] += hr[c] * x[i + r]; }
            y[i + r] += s;
        }
    }
#endif
    for (; i < n; i++) {
        const double* h = Hm + i * NX; const double xi = x[i]; double sum = 0;
        for (int k = 0; k < i; k++) { sum += h[k] * x[k]; y[k] += h[k] * xi; }
        y[i] += sum + h[i] * xi;
    }
}
#else
static void mp_prec(int n, const double* r, double* z) {   // z = D (L L^T)^-1 D r  (f32 triangular solves)
    float* t = mp_t;
    for (int i = 0; i < n; i++) t[i] = (float)(r[i] * mp_D[i]);
    for (int i = n; i < LDF; i++) t[i] = 0;
    // forward, row-oriented: t[i] = (t[i] - L[i][0..i) t[0..i)) / L[i][i]; rows are zero right of the diagonal, so the dot can run
    // over [0, i rounded down to 8) in SIMD with the remaining < 8 elements scalar
    for (int i = 0; i < n; i++) {
        const float* Li = mp_L + i * LDF; const int m = i & ~7;
        float o[1]; dotRf<1>(Li, t, m, o); float s = t[i] - o[0];
        for (int k = m; k < i; k++) s -= Li[k] * t[k];
        t[i] = s / Li[i];
    }
    // backward, row-oriented axpy: t[k] final, then t[0..k) -= L[k][0..k) t[k]
    for (int k = n - 1; k >= 0; k--) {
        const float* Lk = mp_L + k * LDF; const float tk = (t[k] /= Lk[k]);
        int i = 0;
#ifdef __wasm_simd128__
        const v128_t T = wasm_f32x4_splat(tk);
        for (; i + 8 <= k; i += 8) {
            wasm_v128_store(t + i, wasm_f32x4_sub(wasm_v128_load(t + i), wasm_f32x4_mul(wasm_v128_load(Lk + i), T)));
            wasm_v128_store(t + i + 4, wasm_f32x4_sub(wasm_v128_load(t + i + 4), wasm_f32x4_mul(wasm_v128_load(Lk + i + 4), T)));
        }
#endif
        for (; i < k; i++) t[i] -= Lk[i] * tk;
    }
    for (int i = 0; i < n; i++) z[i] = (double)t[i] * mp_D[i];
}
static void mp_matvec(const double* Hm, int n, const double* x, double* y) {   // y = H x, H symmetric (lower triangle, stride NX)
    for (int i = 0; i < n + 2; i++) y[i] = 0;
    int i = 0;
#ifdef __wasm_simd128__
    for (; i + 2 <= n; i += 2) {   // rows i, i+1 together: x and y chunks loaded once
        const double* h0 = Hm + i * NX; const double* h1 = h0 + NX;
        const v128_t X0 = wasm_f64x2_splat(x[i]), X1 = wasm_f64x2_splat(x[i + 1]);
        v128_t s0 = wasm_f64x2_splat(0.0), s1 = s0;
        int k = 0;
        for (; k + 2 <= i; k += 2) {
            const v128_t xv = wasm_v128_load(x + k), a = wasm_v128_load(h0 + k), b = wasm_v128_load(h1 + k);
            s0 = wasm_f64x2_add(s0, wasm_f64x2_mul(a, xv)); s1 = wasm_f64x2_add(s1, wasm_f64x2_mul(b, xv));
            wasm_v128_store(y + k, wasm_f64x2_add(wasm_v128_load(y + k), wasm_f64x2_add(wasm_f64x2_mul(a, X0), wasm_f64x2_mul(b, X1))));
        }
        // k == i (i even): columns i, i+1 of row i+1 and the diagonal of row i
        const double a0 = h0[i], b0 = h1[i], b1 = h1[i + 1];
        y[i] += wasm_f64x2_extract_lane(s0, 0) + wasm_f64x2_extract_lane(s0, 1) + a0 * x[i] + b0 * x[i + 1];
        y[i + 1] += wasm_f64x2_extract_lane(s1, 0) + wasm_f64x2_extract_lane(s1, 1) + b0 * x[i] + b1 * x[i + 1];
    }
#endif
    for (; i < n; i++) {
        const double* h = Hm + i * NX; const double xi = x[i]; double sum = 0;
        for (int k = 0; k < i; k++) { sum += h[k] * x[k]; y[k] += h[k] * xi; }
        y[i] += sum + h[i] * xi;
    }
}
#endif
// H x = b by MP_IT steps of PCG from x = 0 (H intact, mp_L factored), in units: mp_begin, MP_IT x mp_iter, mp_end
static double mp_rz = 0; static bool mp_run = false;
static void mp_begin(int n, const double* b) {
    double *x = mp_x, *r = mp_r, *z = mp_z, *p = mp_p;
    for (int i = 0; i < n; i++) { x[i] = 0; r[i] = b[i]; }
    mp_prec(n, r, z);
    double rz = 0; for (int i = 0; i < n; i++) { p[i] = z[i]; rz += r[i] * z[i]; }
    mp_rz = rz; mp_run = true;
}
static void mp_iter(const double* Hm, int n, int it) {
    if (!mp_run) return;
    double *x = mp_x, *r = mp_r, *z = mp_z, *p = mp_p, *q = mp_q;
    mp_matvec(Hm, n, p, q);
    double pq = 0; for (int i = 0; i < n; i++) pq += p[i] * q[i];
    if (!(pq > 0) || !(mp_rz > 0)) { mp_run = false; return; }
    const double a = mp_rz / pq;
    for (int i = 0; i < n; i++) x[i] += a * p[i];
    if (it == MP_IT - 1) return;
    for (int i = 0; i < n; i++) r[i] -= a * q[i];
    mp_prec(n, r, z);
    double rz2 = 0; for (int i = 0; i < n; i++) rz2 += r[i] * z[i];
    const double be = rz2 / mp_rz; mp_rz = rz2;
    for (int i = 0; i < n; i++) p[i] = z[i] + be * p[i];
}
static bool mp_end(int n, double* b) {   // b <- x; false if not finite
    for (int i = 0; i < n; i++) { if (!std::isfinite(mp_x[i])) return false; b[i] = mp_x[i]; }
    return true;
}
static bool mp_solve(const double* Hm, int n, double* b) {
    mp_begin(n, b);
    for (int it = 0; it < MP_IT; it++) mp_iter(Hm, n, it);
    return mp_end(n, b);
}
#endif

// H x = b with H (lower triangle, stride ld) Jacobi-scaled, factored in single precision, then REFINE steps of
// iterative refinement in double. H is left unchanged. false if the float factorization fails.
#ifndef REFINE
#define REFINE 2
#endif
static bool solve_f32(const double* H, int n, int ld, double* x) {
    static float Lf[(2 + 15 * 64) * 64];   // generous; n <= NX
    static double D[256], r[256], y[256];
    for (int i = 0; i < n; i++) { const double d = H[i * ld + i]; if (!(d > 0)) return false; D[i] = 1.0 / std::sqrt(d); }
    const int lf = (n + 3) & ~3;
    for (int i = 0; i < n; i++) { float* li = Lf + i * lf; const double* hi = H + i * ld; for (int j = 0; j <= i; j++) li[j] = (float)(hi[j] * D[i] * D[j]); }
    for (int j = 0; j < n; j++) {
        float* Lj = Lf + j * lf;
        const float d0 = Lj[j] - dotf(Lj, Lj, j);
        if (!(d0 > 1e-30f)) return false;
        const float d = std::sqrt(d0); Lj[j] = d; const float id = 1.0f / d;
        for (int i = j + 1; i < n; i++) { float* Li = Lf + i * lf; Li[j] = (Li[j] - dotf(Li, Lj, j)) * id; }
    }
    auto lsolve = [&](double* v) {   // v <- (L L^T)^-1 v  (scaled system)
        for (int i = 0; i < n; i++) { const float* Li = Lf + i * lf; double s = v[i]; for (int k = 0; k < i; k++) s -= (double)Li[k] * v[k]; v[i] = s / Li[i]; }
        for (int i = n - 1; i >= 0; i--) { double s = v[i]; for (int k = i + 1; k < n; k++) s -= (double)Lf[k * lf + i] * v[k]; v[i] = s / Lf[i * lf + i]; }
    };
    for (int i = 0; i < n; i++) { r[i] = x[i]; y[i] = x[i] * D[i]; }   // r = b (unscaled), y = scaled rhs
    lsolve(y);
    for (int i = 0; i < n; i++) x[i] = y[i] * D[i];
    for (int it = 0; it < REFINE; it++) {
        // residual b - H x with the symmetric lower-triangle H
        for (int i = 0; i < n; i++) y[i] = r[i];
        for (int i = 0; i < n; i++) {
            const double* hi = H + i * ld; double s = 0;
            for (int j = 0; j < i; j++) { s += hi[j] * x[j]; y[j] -= hi[j] * x[i]; }
            y[i] -= s + hi[i] * x[i];
        }
        for (int i = 0; i < n; i++) y[i] *= D[i];
        lsolve(y);
        for (int i = 0; i < n; i++) x[i] += y[i] * D[i];
    }
    return true;
}
