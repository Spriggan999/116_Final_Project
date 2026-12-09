#if IMU_FAST && SHARED_BIAS && defined(__wasm_simd128__)
// IMU_FAST: the same factor with the Jacobian stored by rows (9 x 26, J[a][c]) and its sparsity used: every pair of columns
// (c, c+1) is nonzero only in a contiguous row range (skr0/skr1), every single column in rows ir0..ir1. M = Omega J by row
// pairs, H = J^T M by column pairs of M (two Hessian entries per SIMD multiply), g = M^T r. Same maths as add_imu; sums in
// another order (rounding-level differences).
constexpr int imc_r0(int c) { return c < 3 ? 0 : c < 9 ? 3 : c < 12 ? 0 : c < 15 ? 3 : c < 18 ? 6 : c < 21 ? 0 : 3; }
constexpr int imc_r1(int c) { return c < 3 ? 9 : c < 6 ? 6 : c < 9 ? 9 : c < 12 ? 3 : c < 15 ? 6 : 9; }
constexpr int imf_r0(int q) { return imc_r0(2 * q) < imc_r0(2 * q + 1) ? imc_r0(2 * q) : imc_r0(2 * q + 1); }
constexpr int imf_r1(int q) { return imc_r1(2 * q) > imc_r1(2 * q + 1) ? imc_r1(2 * q) : imc_r1(2 * q + 1); }
// M[a][2q..2q+1] = sum over the pair's nonzero rows b of Omega[a][b] J[b][2q..2q+1] (OS: splats of row a of Omega)
template <int Q> static inline void imf_mrow(const v128_t* OS, const double (*J)[26], double* Ma) {
    if constexpr (Q < 13) {
        v128_t s = wasm_f64x2_mul(OS[imf_r0(Q)], wasm_v128_load(&J[imf_r0(Q)][2 * Q]));
#pragma clang loop unroll(full)
        for (int b = imf_r0(Q) + 1; b < imf_r1(Q); b++) s = wasm_f64x2_add(s, wasm_f64x2_mul(OS[b], wasm_v128_load(&J[b][2 * Q])));
        wasm_v128_store(Ma + 2 * Q, s);
        imf_mrow<Q + 1>(OS, J, Ma);
    }
}
// H row c (J column c) against M column pairs (d, d+1), d <= c, added into Hs
template <int C> static inline void imf_hrow(const double (*J)[26], const double (*M)[26], int F0) {
    if constexpr (C < 26) {
        constexpr int a0 = imc_r0(C), a1 = imc_r1(C), nq = (C >> 1) + 1;
        v128_t S[9];
#pragma clang loop unroll(full)
        for (int a = a0; a < a1; a++) S[a] = wasm_f64x2_splat(J[a][C]);
        alignas(16) double h[26];
#pragma clang loop unroll(full)
        for (int q = 0; q < nq; q++) {
            v128_t s = wasm_f64x2_mul(S[a0], wasm_v128_load(&M[a0][2 * q]));
#pragma clang loop unroll(full)
            for (int a = a0 + 1; a < a1; a++) s = wasm_f64x2_add(s, wasm_f64x2_mul(S[a], wasm_v128_load(&M[a][2 * q])));
            if (C < 18 && 2 * q + 1 <= C) { double* p = Hs + (F0 + C) * NX + F0 + 2 * q; wasm_v128_store(p, wasm_f64x2_add(wasm_v128_load(p), s)); }
            else wasm_v128_store(h + 2 * q, s);
        }
        if (C < 18) { if (!(C & 1)) Hs[(F0 + C) * NX + F0 + C] += h[C]; }
        else if (C < 24) {   // bias row gi = 2 + (C - 18): frame columns lie below it (transposed), biases to its left
            constexpr int gc = 2 + (C - 18);
#pragma clang loop unroll(full)
            for (int d = 0; d < 18; d++) Hs[(F0 + d) * NX + gc] += h[d];
#pragma clang loop unroll(full)
            for (int d = 18; d <= C; d++) Hs[gc * NX + 2 + (d - 18)] += h[d];
        } else {   // gravity row gi = C - 24: everything else lies below it
            constexpr int gc = C - 24;
#pragma clang loop unroll(full)
            for (int d = 0; d < 18; d++) Hs[(F0 + d) * NX + gc] += h[d];
#pragma clang loop unroll(full)
            for (int d = 18; d < 24; d++) Hs[(2 + (d - 18)) * NX + gc] += h[d];
#pragma clang loop unroll(full)
            for (int d = 24; d <= C; d++) Hs[gc * NX + (d - 24)] += h[d];
        }
        imf_hrow<C + 1>(J, M, F0);
    }
}
static void add_imu_fast(int k) {
    Pre& P = pre[k]; pre_info(P);
    const Frame& A = fr[k - 1]; const Frame& B = fr[k];
    double dbg[3], dba[3]; for (int i = 0; i < 3; i++) { dbg[i] = A.bg[i] - P.bg0[i]; dba[i] = A.ba[i] - P.ba0[i]; }
    double t[3]; mv(P.Jrg, dbg, t);
    const M3 dRc = mmul(P.dR, expso3(t));
    double dvc[3], dpc[3], t1[3], t2[3];
    mv(P.Jvg, dbg, t1); mv(P.Jva, dba, t2); for (int i = 0; i < 3; i++) dvc[i] = P.dv[i] + t1[i] + t2[i];
    mv(P.Jpg, dbg, t1); mv(P.Jpa, dba, t2); for (int i = 0; i < 3; i++) dpc[i] = P.dp[i] + t1[i] + t2[i];
    const double T = P.T;
    const M3 RiT = mtr(A.R);
    const M3 E = mmul(mmul(mtr(dRc), RiT), B.R);
    double r[9]; logso3(E, r);
    double xp[3], xv[3], ip[3], iv[3];
    for (int i = 0; i < 3; i++) { xp[i] = B.p[i] - A.p[i] - A.v[i] * T - 0.5 * gw[i] * T * T; xv[i] = B.v[i] - A.v[i] - gw[i] * T; }
    mv(RiT, xp, ip); mv(RiT, xv, iv);
    for (int i = 0; i < 3; i++) { r[3 + i] = ip[i] - dpc[i]; r[6 + i] = iv[i] - dvc[i]; }
    alignas(16) static double J[9][26], M[9][26];
    {   const v128_t z = wasm_f64x2_splat(0.0); for (int a = 0; a < 9; a++) for (int c = 0; c < 26; c += 2) wasm_v128_store(&J[a][c], z); }
    auto put = [&](int r0, int c0, const M3& m, double sc) { for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) J[r0 + a][c0 + b] = sc * m.m[3 * a + b]; };
    M3 Jri = eye3(); { M3 S = skew(r); for (int i = 0; i < 9; i++) Jri.m[i] += 0.5 * S.m[i]; }
    put(0, 0, mmul(Jri, mmul(mtr(B.R), A.R)), -1);
    put(0, 9, Jri, 1);
    put(0, 18, mmul(Jri, mmul(mtr(E), P.Jrg)), -1);
    put(3, 0, skew(ip), 1); put(3, 3, RiT, -1); put(3, 6, RiT, -T); put(3, 12, RiT, 1); put(3, 18, P.Jpg, -1); put(3, 21, P.Jpa, -1);
    put(6, 0, skew(iv), 1); put(6, 6, RiT, -1); put(6, 15, RiT, 1); put(6, 18, P.Jvg, -1); put(6, 21, P.Jva, -1);
    {
        double b1[3], b2[3]; gbasis(b1, b2);
        double c1[3], c2[3]; mv(RiT, b1, c1); mv(RiT, b2, c2);
        for (int i = 0; i < 3; i++) {
            J[3 + i][24] = -0.5 * T * T * 9.81 * c1[i]; J[3 + i][25] = -0.5 * T * T * 9.81 * c2[i];
            J[6 + i][24] = -T * 9.81 * c1[i]; J[6 + i][25] = -T * 9.81 * c2[i];
        }
    }
    const double* Om = P.I9;
    // M = Omega J, column pair q only over its nonzero rows
    for (int a = 0; a < 9; a++) {
        v128_t OS[9]; for (int b = 0; b < 9; b++) OS[b] = wasm_f64x2_splat(Om[9 * a + b]);
        imf_mrow<0>(OS, J, M[a]);
    }
    {   double cost = 0; for (int a = 0; a < 9; a++) { double s = 0; for (int b = 0; b < 9; b++) s += Om[9 * a + b] * r[b]; cost += r[a] * s; } imu_cost += cost; }
    // g = M^T r
    alignas(16) double g[26];
    for (int q = 0; q < 13; q++) { v128_t s = wasm_f64x2_splat(0.0); for (int a = 0; a < 9; a++) s = wasm_f64x2_add(s, wasm_f64x2_mul(wasm_f64x2_splat(r[a]), wasm_v128_load(&M[a][2 * q]))); wasm_v128_store(g + 2 * q, s); }
    const int F0 = FB(k - 1);   // the two frames' 18 columns are contiguous in H; biases at 2..7, gravity at 0..1
    for (int c = 0; c < 18; c++) gs[F0 + c] += g[c];
    for (int c = 0; c < 6; c++) gs[2 + c] += g[18 + c];
    gs[0] += g[24]; gs[1] += g[25];
    if (!want_H) return;
    imf_hrow<0>(J, M, F0);
}
#endif
