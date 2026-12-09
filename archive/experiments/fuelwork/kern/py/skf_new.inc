// R rows (stride LD) dot b over q 4-element chunks (an odd one first, then pairs as 8-element steps)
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
#ifdef KBENCH
static double kb_comp[4];
#endif
static double skf_col(int j, bool& ok) {   // column j of L (rows below j); returns the cost-model count of the work done
    double* Aj = Hk + j * LQ + 8;
    const int a = sk_sg[j], fj = sg_f[a];
    int q = (j - fj + 3) >> 2;
    double o1[1]; dotRq<LQ, 1>(Aj + j - 4 * q, Aj + j - 4 * q, q, o1);
    const double d0 = Aj[j] - o1[0];
    if (!(d0 > 1e-300)) { ok = false; return 0; }
    const double d = std::sqrt(d0); Aj[j] = d; const double id = 1.0 / d;
    double mac = 4.0 * q, rows = 0, grp = 0;
    int b = a, i = j + 1, i1 = sg_p[a] + sg_l[a];
    for (;;) {
        int bb = b + 1;   // run of rows [i, i1) from consecutive eligible segments
        while (bb < sg_n && sg_f[bb] <= j) { i1 += sg_l[bb]; bb++; }
        rows += i1 - i;
        while (i < i1) {   // groups of 8 / 4 / 2 / 1 rows; a group's dot products start at its segments' smallest profile start
            const int r = i1 - i, g = r >= 8 ? 8 : r >= 4 ? 4 : r >= 2 ? 2 : 1;
            int ks = sg_f[sk_sg[i]]; for (int s2 = sk_sg[i] + 1; s2 <= sk_sg[i + g - 1]; s2++) if (sg_f[s2] < ks) ks = sg_f[s2];
            if (ks < fj) ks = fj;
            q = (j - ks + 3) >> 2; const int k0 = j - 4 * q;
            double* Ai = Hk + i * LQ + 8;
            if (g == 8) skf_rows<8>(Ai, Aj, j, k0, q, id); else if (g == 4) skf_rows<4>(Ai, Aj, j, k0, q, id);
            else if (g == 2) skf_rows<2>(Ai, Aj, j, k0, q, id); else skf_rows<1>(Ai, Aj, j, k0, q, id);
            mac += 4.0 * q * g; grp++; i += g;
        }
        b = bb; while (b < sg_n && sg_f[b] > j) b++;
        if (b >= sg_n) break;
        i = sg_p[b]; i1 = i + sg_l[b];
    }
#ifdef KBENCH
    kb_comp[0] = mac; kb_comp[1] = rows; kb_comp[2] = grp;
#endif
    return CU_SKM * mac + CU_SKR * rows + CU_SKG * grp + CU_SKC;
}
static void skf_solve(double* x) {   // x <- H^-1 x through the permuted profile factor, by segments
    const int n = sk_n; double* y = sky_y + 8; (void)n;
    for (int s2 = 0; s2 < sg_n; s2++) { const int p = sg_p[s2], o = sg_o[s2]; for (int t = 0; t < sg_l[s2]; t++) y[p + t] = x[o + t]; }
    for (int s2 = 0; s2 < sg_n; s2++) {   // forward: the segment's rows against y[f..p) together, then its triangle
        const int p = sg_p[s2], l = sg_l[s2], q = (p - sg_f[s2] + 3) >> 2, k0 = p - 4 * q;
        double* L0 = Hk + p * LQ + 8; double o[8];
        if (l == 3) dotRq<LQ, 3>(L0 + k0, y + k0, q, o); else if (l == 6) dotRq<LQ, 6>(L0 + k0, y + k0, q, o); else dotRq<LQ, 8>(L0 + k0, y + k0, q, o);
        for (int t = 0; t < l; t++) { const double* Lt = L0 + t * LQ; double v = y[p + t] - o[t]; for (int u = 0; u < t; u++) v -= Lt[p + u] * y[p + u]; y[p + t] = v / Lt[p + t]; }
    }
    for (int s2 = sg_n - 1; s2 >= 0; s2--) {   // backward: the segment's triangle, then y[f..p) -= L[seg rows][f..p)^T y[seg rows]
        const int p = sg_p[s2], l = sg_l[s2]; const double* L0 = Hk + p * LQ + 8;
        for (int t = l - 1; t >= 0; t--) { double v = y[p + t]; for (int u = t + 1; u < l; u++) v -= L0[u * LQ + p + t] * y[p + u]; y[p + t] = v / L0[t * LQ + p + t]; }
        int i = p - 2 * ((p - sg_f[s2] + 1) >> 1);
#ifdef __wasm_simd128__
        v128_t Y[8]; for (int t = 0; t < l; t++) Y[t] = wasm_f64x2_splat(y[p + t]);
        if (l == 3) for (; i < p; i += 2) { v128_t v = wasm_v128_load(y + i); for (int t = 0; t < 3; t++) v = wasm_f64x2_sub(v, wasm_f64x2_mul(wasm_v128_load(L0 + t * LQ + i), Y[t])); wasm_v128_store(y + i, v); }
        else if (l == 6) for (; i < p; i += 2) { v128_t v = wasm_v128_load(y + i); for (int t = 0; t < 6; t++) v = wasm_f64x2_sub(v, wasm_f64x2_mul(wasm_v128_load(L0 + t * LQ + i), Y[t])); wasm_v128_store(y + i, v); }
        else for (; i < p; i += 2) { v128_t v = wasm_v128_load(y + i); for (int t = 0; t < 8; t++) v = wasm_f64x2_sub(v, wasm_f64x2_mul(wasm_v128_load(L0 + t * LQ + i), Y[t])); wasm_v128_store(y + i, v); }
#else
        for (; i < p; i++) { double v = y[i]; for (int t = 0; t < l; t++) v -= L0[t * LQ + i] * y[p + t]; y[i] = v; }
#endif
    }
    for (int s2 = 0; s2 < sg_n; s2++) { const int p = sg_p[s2], o = sg_o[s2]; for (int t = 0; t < sg_l[s2]; t++) x[o + t] = y[p + t]; }
}
