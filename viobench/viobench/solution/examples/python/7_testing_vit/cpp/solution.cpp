// H-Net dynamic-chunking ViT VIO (EECS 116 Project 3, 7_testing_vit). Inference of model.py, then integration.
//
// Every frame k >= 1: green channel 2x2-averaged to 120x160 for frames k-1 and k, jointly normalized, 4x4 patches
// -> 1200 tokens -> encoder -> cosine routing p_t = (1 - cos(q_t, k_{t-1})) / 2 in serpentine order -> boundary
// tokens (at most KMAX) -> main Transformer with an IMU token and a CLS token -> EMA dechunk -> decoder -> head:
// velocity (m/s) and rotation rate (rad/s) in camera k-1 axes. Integration: p_k = p_{k-1} + R_{k-1} v dt,
// R_k = R_{k-1} Exp(w dt), with w from the net (ROT_SRC 0), the gyro (1) or the gyro minus a bias learned from the
// net (2, time constant TAU_B s).
// Weights: weights.bin (export.py) embedded with #embed in the wasm build; read from $VIT_WEIGHTS on the host.
// Numerics: float32, 4-wide vectors (wasm SIMD / host SSE via vector extensions), own exp so host == wasm closely.
#include "viobench_abi.h"
#include "weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef ROT_SRC
#define ROT_SRC 0
#endif
#ifndef TAU_B
#define TAU_B 10.0
#endif

#define GH 30
#define GW 40
#define NT (GH * GW)
#define IH 120
#define IW 160
#define DH (D1 / HEADS)
#define LMAX (KMAX + 2)
#define HID_MAIN (4 * D1)
#define HID0 (4 * D0)

typedef float v4 __attribute__((vector_size(16)));
static inline v4 ld(const float* p) { v4 v; std::memcpy(&v, p, 16); return v; }
static inline void st(float* p, v4 v) { std::memcpy(p, &v, 16); }
static inline v4 splat(float x) { return (v4){x, x, x, x}; }
static inline float hsum(v4 v) { return (v[0] + v[1]) + (v[2] + v[3]); }

#ifdef __wasm__
alignas(16) static const unsigned char WBLOB[] = {
#embed "weights.bin"
};
static const float* WB = (const float*)(const void*)WBLOB;
#else
static float* WB = nullptr;
#endif

namespace {
// ------------------------------------------------------------------------------------------------ math
inline float fexp(float x) {   // Cephes expf
    x = x > 88.0f ? 88.0f : (x < -87.0f ? -87.0f : x);
    const float n = std::floor(x * 1.44269504088896341f + 0.5f);
    const float r = x - n * 0.693359375f + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f; p = p * r + 5.0000001201e-1f;
    const float e = p * r * r + r + 1.0f;
    const int32_t bits = ((int32_t)n + 127) << 23; float s; std::memcpy(&s, &bits, 4);
    return e * s;
}
inline float gelu(float x) {   // tanh approximation, as torch gelu(approximate='tanh')
    const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float t = fexp(-2.0f * std::fabs(u));
    const float th = (1.0f - t) / (1.0f + t);
    return 0.5f * x * (1.0f + (u < 0 ? -th : th));
}

// ------------------------------------------------------------------------------------------------ weights
struct Lin { const float *w, *b; int din, dout; };
struct Conv { const float *n1, *dw, *dwb, *n2; Lin fc1, fc2; };
struct Attn { const float* n1; Lin qkv, proj; const float* n2; Lin fc1, fc2; };
struct Net {
    Lin patch; const float* pos;
    Conv enc[N_ENC]; const float* enc_norm; Lin wq, wk; const float* expand;
    Lin imu0, imu2; const float* cls;
    Attn main[N_MAIN]; const float* main_norm; Lin resid;
    Conv dec[N_DEC]; const float* dec_norm; Lin head0, head2;
#if WINDOW
    Lin inp; const float* tpos; Attn t[T_LAYERS]; const float* t_norm; Lin out0, out2;
#endif
} N;
size_t wcur;
const float* take(size_t n) { const float* p = WB + wcur; wcur += n; return p; }
Lin lin(int din, int dout, bool bias = true) { Lin l; l.w = take((size_t)din * dout); l.b = bias ? take(dout) : nullptr; l.din = din; l.dout = dout; return l; }
Conv conv(int d) { Conv c; c.n1 = take(d); c.dw = take(9 * (size_t)d); c.dwb = take(d); c.n2 = take(d); c.fc1 = lin(d, 4 * d); c.fc2 = lin(4 * d, d); return c; }
bool load_net() {
    wcur = 0;
    N.patch = lin(32, D0); N.pos = take((size_t)NT * D0);
    for (int i = 0; i < N_ENC; i++) N.enc[i] = conv(D0);
    N.enc_norm = take(D0); N.wq = lin(D0, D0, false); N.wk = lin(D0, D0, false); N.expand = take(D1 - D0);
    N.imu0 = lin(121, D1); N.imu2 = lin(D1, D1); N.cls = take(D1);
    for (int i = 0; i < N_MAIN; i++) {
        Attn& a = N.main[i];
        a.n1 = take(D1); a.qkv = lin(D1, 3 * D1); a.proj = lin(D1, D1); a.n2 = take(D1); a.fc1 = lin(D1, 4 * D1); a.fc2 = lin(4 * D1, D1);
    }
    N.main_norm = take(D1); N.resid = lin(D0, D0);
    for (int i = 0; i < N_DEC; i++) N.dec[i] = conv(D0);
    N.dec_norm = take(D0); N.head0 = lin(D0 + 2 * D1, 256); N.head2 = lin(256, 6);
#if WINDOW
    N.inp = lin(D0 + 2 * D1, DT); N.tpos = take((size_t)WINDOW * DT);
    for (int i = 0; i < T_LAYERS; i++) {
        Attn& a = N.t[i];
        a.n1 = take(DT); a.qkv = lin(DT, 3 * DT); a.proj = lin(DT, DT); a.n2 = take(DT); a.fc1 = lin(DT, 4 * DT); a.fc2 = lin(4 * DT, DT);
    }
    N.t_norm = take(DT); N.out0 = lin(DT, 256); N.out2 = lin(256, 6);
#endif
    return wcur == (size_t)N_WEIGHTS;
}

// ------------------------------------------------------------------------------------------------ kernels
// Y (n, dout) = X (n, din) W + b; W stored (din, dout). dout % 16 == 0 uses 4 rows x 16 outputs register blocks.
void linear(const float* X, int n, const Lin& L, float* Y) {
    const int din = L.din, dout = L.dout;
    if (dout % 16 != 0) {
        for (int r = 0; r < n; r++)
            for (int o = 0; o < dout; o++) {
                float s = L.b ? L.b[o] : 0.0f;
                for (int i = 0; i < din; i++) s += X[(size_t)r * din + i] * L.w[(size_t)i * dout + o];
                Y[(size_t)r * dout + o] = s;
            }
        return;
    }
    int r = 0;
    for (; r + 4 <= n; r += 4) {
        const float *x0 = X + (size_t)r * din, *x1 = x0 + din, *x2 = x1 + din, *x3 = x2 + din;
        for (int o = 0; o < dout; o += 16) {
            v4 b0 = splat(0), b1 = b0, b2 = b0, b3 = b0;
            if (L.b) { b0 = ld(L.b + o); b1 = ld(L.b + o + 4); b2 = ld(L.b + o + 8); b3 = ld(L.b + o + 12); }
            v4 a00 = b0, a01 = b1, a02 = b2, a03 = b3, a10 = b0, a11 = b1, a12 = b2, a13 = b3;
            v4 a20 = b0, a21 = b1, a22 = b2, a23 = b3, a30 = b0, a31 = b1, a32 = b2, a33 = b3;
            const float* w = L.w + o;
            for (int i = 0; i < din; i++, w += dout) {
                const v4 w0 = ld(w), w1 = ld(w + 4), w2 = ld(w + 8), w3 = ld(w + 12);
                v4 s = splat(x0[i]); a00 += s * w0; a01 += s * w1; a02 += s * w2; a03 += s * w3;
                s = splat(x1[i]); a10 += s * w0; a11 += s * w1; a12 += s * w2; a13 += s * w3;
                s = splat(x2[i]); a20 += s * w0; a21 += s * w1; a22 += s * w2; a23 += s * w3;
                s = splat(x3[i]); a30 += s * w0; a31 += s * w1; a32 += s * w2; a33 += s * w3;
            }
            float* y = Y + (size_t)r * dout + o;
            st(y, a00); st(y + 4, a01); st(y + 8, a02); st(y + 12, a03); y += dout;
            st(y, a10); st(y + 4, a11); st(y + 8, a12); st(y + 12, a13); y += dout;
            st(y, a20); st(y + 4, a21); st(y + 8, a22); st(y + 12, a23); y += dout;
            st(y, a30); st(y + 4, a31); st(y + 8, a32); st(y + 12, a33);
        }
    }
    for (; r < n; r++) {
        const float* x0 = X + (size_t)r * din;
        for (int o = 0; o < dout; o += 16) {
            v4 a0 = splat(0), a1 = a0, a2 = a0, a3 = a0;
            if (L.b) { a0 = ld(L.b + o); a1 = ld(L.b + o + 4); a2 = ld(L.b + o + 8); a3 = ld(L.b + o + 12); }
            const float* w = L.w + o;
            for (int i = 0; i < din; i++, w += dout) {
                const v4 s = splat(x0[i]);
                a0 += s * ld(w); a1 += s * ld(w + 4); a2 += s * ld(w + 8); a3 += s * ld(w + 12);
            }
            float* y = Y + (size_t)r * dout + o;
            st(y, a0); st(y + 4, a1); st(y + 8, a2); st(y + 12, a3);
        }
    }
}

void rmsnorm(const float* X, int n, int d, const float* w, float* Y) {
    for (int r = 0; r < n; r++) {
        const float* x = X + (size_t)r * d; float* y = Y + (size_t)r * d;
        v4 acc = splat(0);
        for (int i = 0; i < d; i += 4) { const v4 v = ld(x + i); acc += v * v; }
        const float s = 1.0f / std::sqrt(hsum(acc) / d + 1e-6f);
        const v4 sv = splat(s);
        for (int i = 0; i < d; i += 4) st(y + i, ld(x + i) * sv * ld(w + i));
    }
}

void gelu_inplace(float* x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = gelu(x[i]); }

// ------------------------------------------------------------------------------------------------ buffers
alignas(16) float g_x[NT * D0], g_t[NT * D0], g_n[NT * D0], g_hid[NT * HID0], g_xh[NT * D0];
alignas(16) float g_q[NT * D0], g_k[NT * D0], g_p[NT];
int g_keep[NT], g_sel[NT], g_order[NT];
alignas(16) float g_z[LMAX * D1], g_zn[LMAX * D1], g_qkv[LMAX * 3 * D1], g_mh[LMAX * HID_MAIN], g_ao[LMAX * D1];
alignas(16) float g_kt[DH * (LMAX + 4)], g_sc[LMAX + 4], g_zbar[KMAX * D1];
alignas(16) float g_img[2 * IH * IW];
uint8_t g_prev[IH * IW], g_cur[IH * IW];

// x (grid, D0) += ConvBlock
void conv_block(const Conv& c, float* x) {
    rmsnorm(x, NT, D0, c.n1, g_n);
    for (int y = 0; y < GH; y++)
        for (int xx = 0; xx < GW; xx++) {
            float* out = g_t + (size_t)(y * GW + xx) * D0;
            for (int i = 0; i < D0; i += 4) {
                v4 acc = ld(c.dwb + i);
                for (int dy = -1; dy <= 1; dy++) {
                    const int yy = y + dy; if (yy < 0 || yy >= GH) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        const int x2 = xx + dx; if (x2 < 0 || x2 >= GW) continue;
                        acc += ld(g_n + (size_t)(yy * GW + x2) * D0 + i) * ld(c.dw + (size_t)(3 * (dy + 1) + dx + 1) * D0 + i);
                    }
                }
                st(out + i, acc);
            }
        }
    for (size_t i = 0; i < (size_t)NT * D0; i += 4) st(x + i, ld(x + i) + ld(g_t + i));
    rmsnorm(x, NT, D0, c.n2, g_n);
    linear(g_n, NT, c.fc1, g_hid); gelu_inplace(g_hid, (size_t)NT * HID0);
    linear(g_hid, NT, c.fc2, g_t);
    for (size_t i = 0; i < (size_t)NT * D0; i += 4) st(x + i, ld(x + i) + ld(g_t + i));
}

// z (L, D) += attention block (H heads); causal: query i attends to keys j <= i only.
// Buffers are sized for D1 / LMAX; the temporal model uses D = DT <= D1 and L <= WINDOW <= LMAX.
void attn_block(const Attn& a, float* z, int L, int D, int H, bool causal) {
    const int dh = D / H;
    rmsnorm(z, L, D, a.n1, g_zn);
    linear(g_zn, L, a.qkv, g_qkv);
    const float scale = 1.0f / std::sqrt((float)dh);
    for (int h = 0; h < H; h++) {
        for (int d = 0; d < dh; d++) {
            float* kt = g_kt + (size_t)d * (LMAX + 4);
            for (int j = 0; j < L; j++) kt[j] = g_qkv[(size_t)j * 3 * D + D + h * dh + d];
            for (int j = L; j < ((L + 3) & ~3); j++) kt[j] = 0;
        }
        for (int i = 0; i < L; i++) {
            const int lk = causal ? i + 1 : L;                      // keys 0 .. lk-1
            const float* q = g_qkv + (size_t)i * 3 * D + h * dh;
            for (int j = 0; j < lk; j += 4) {
                v4 s = splat(0);
                for (int d = 0; d < dh; d++) s += splat(q[d]) * ld(g_kt + (size_t)d * (LMAX + 4) + j);
                st(g_sc + j, s * splat(scale));
            }
            float m = g_sc[0];
            for (int j = 1; j < lk; j++) m = g_sc[j] > m ? g_sc[j] : m;
            float sum = 0;
            for (int j = 0; j < lk; j++) { g_sc[j] = fexp(g_sc[j] - m); sum += g_sc[j]; }
            const float inv = 1.0f / sum;
            float* o = g_ao + (size_t)i * D + h * dh;
            for (int d = 0; d < dh; d += 4) {
                v4 acc = splat(0);
                for (int j = 0; j < lk; j++) acc += splat(g_sc[j]) * ld(g_qkv + (size_t)j * 3 * D + 2 * D + h * dh + d);
                st(o + d, acc * splat(inv));
            }
        }
    }
    linear(g_ao, L, a.proj, g_zn);
    for (size_t i = 0; i < (size_t)L * D; i += 4) st(z + i, ld(z + i) + ld(g_zn + i));
    rmsnorm(z, L, D, a.n2, g_zn);
    linear(g_zn, L, a.fc1, g_mh); gelu_inplace(g_mh, (size_t)L * 4 * D);
    linear(g_mh, L, a.fc2, g_zn);
    for (size_t i = 0; i < (size_t)L * D; i += 4) st(z + i, ld(z + i) + ld(g_zn + i));
}

#if WINDOW
static_assert(DT <= D1 && WINDOW <= LMAX && DT % 16 == 0, "temporal model must fit the main-network buffers");
// Ring of the last WINDOW frame features (after inp); window right-aligned: token i of l has position WINDOW - l + i.
alignas(16) float g_ring[WINDOW * DT], g_tz[WINDOW * DT];
int g_nring = 0;
void temporal(const float* feat, float out[6]) {
    if (g_nring == WINDOW) { std::memmove(g_ring, g_ring + DT, (size_t)(WINDOW - 1) * DT * sizeof(float)); g_nring--; }
    linear(feat, 1, N.inp, g_ring + (size_t)g_nring * DT); g_nring++;
    const int l = g_nring;
    for (int i = 0; i < l; i++) {
        const float* pe = N.tpos + (size_t)(WINDOW - l + i) * DT;
        for (int d = 0; d < DT; d += 4) st(g_tz + (size_t)i * DT + d, ld(g_ring + (size_t)i * DT + d) + ld(pe + d));
    }
    for (int i = 0; i < T_LAYERS; i++) attn_block(N.t[i], g_tz, l, DT, T_HEADS, true);
    rmsnorm(g_tz + (size_t)(l - 1) * DT, 1, DT, N.t_norm, g_zn);
    float h1[256];
    linear(g_zn, 1, N.out0, h1); gelu_inplace(h1, 256); linear(h1, 1, N.out2, out);
}
#endif

// Full network: g_img (2 normalized planes), imu features (121) -> out[6] (vel, rot)
void forward(const float* feat, float out[6]) {
    // patches: feature c*16 + py*4 + px
    for (int gy = 0; gy < GH; gy++)
        for (int gx = 0; gx < GW; gx++) {
            float f[32];
            for (int c = 0; c < 2; c++)
                for (int py = 0; py < 4; py++)
                    for (int px = 0; px < 4; px++) f[c * 16 + py * 4 + px] = g_img[c * IH * IW + (gy * 4 + py) * IW + gx * 4 + px];
            float* y = g_x + (size_t)(gy * GW + gx) * D0;
            linear(f, 1, N.patch, y);
            const float* pe = N.pos + (size_t)(gy * GW + gx) * D0;
            for (int i = 0; i < D0; i += 4) st(y + i, ld(y + i) + ld(pe + i));
        }
    for (int i = 0; i < N_ENC; i++) conv_block(N.enc[i], g_x);
    rmsnorm(g_x, NT, D0, N.enc_norm, g_n);
    for (int t = 0; t < NT; t++) std::memcpy(g_xh + (size_t)t * D0, g_n + (size_t)g_order[t] * D0, D0 * sizeof(float));

    // routing
    linear(g_xh, NT, N.wq, g_q); linear(g_xh, NT, N.wk, g_k);
    for (int t = 0; t < NT; t++) {
        float* q = g_q + (size_t)t * D0; float* k = g_k + (size_t)t * D0;
        v4 aq = splat(0), ak = splat(0);
        for (int i = 0; i < D0; i += 4) { const v4 a = ld(q + i), b = ld(k + i); aq += a * a; ak += b * b; }
        const float nq = std::max(std::sqrt(hsum(aq)), 1e-12f), nk = std::max(std::sqrt(hsum(ak)), 1e-12f);
        const v4 iq = splat(1.0f / nq), ik = splat(1.0f / nk);
        for (int i = 0; i < D0; i += 4) { st(q + i, ld(q + i) * iq); st(k + i, ld(k + i) * ik); }
    }
    g_p[0] = 1.0f;
    for (int t = 1; t < NT; t++) {
        v4 acc = splat(0);
        for (int i = 0; i < D0; i += 4) acc += ld(g_q + (size_t)t * D0 + i) * ld(g_k + (size_t)(t - 1) * D0 + i);
        float p = 0.5f * (1.0f - hsum(acc));
        g_p[t] = p < 0 ? 0 : (p > 1 ? 1 : p);
    }
    int count = 0;
    for (int t = 0; t < NT; t++) { g_keep[t] = g_p[t] >= 0.5f; count += g_keep[t]; }
    if (count > KMAX) {   // keep the KMAX highest p among the boundaries
        float tmp[NT]; int m = 0;
        for (int t = 0; t < NT; t++) if (g_keep[t]) tmp[m++] = g_p[t];
        std::nth_element(tmp, tmp + (KMAX - 1), tmp + m, [](float a, float b) { return a > b; });
        const float kth = tmp[KMAX - 1];
        count = 0;
        for (int t = 0; t < NT; t++) { g_keep[t] = g_keep[t] && g_p[t] >= kth && count < KMAX; count += g_keep[t]; }
    }
    int L = 0;
    for (int t = 0; t < NT; t++) if (g_keep[t]) g_sel[L++] = t;

    // main network on [IMU, CLS, chunks]
    float* z = g_z;
    {
        float h[D1];
        linear(feat, 1, N.imu0, h); gelu_inplace(h, D1); linear(h, 1, N.imu2, z);
    }
    std::memcpy(z + D1, N.cls, D1 * sizeof(float));
    for (int j = 0; j < L; j++) {
        float* r = z + (size_t)(2 + j) * D1;
        std::memcpy(r, g_xh + (size_t)g_sel[j] * D0, D0 * sizeof(float));
        std::memcpy(r + D0, N.expand, (D1 - D0) * sizeof(float));
    }
    const int LZ = L + 2;
    for (int i = 0; i < N_MAIN; i++) attn_block(N.main[i], z, LZ, D1, HEADS, false);
    rmsnorm(z, LZ, D1, N.main_norm, g_zn);
    const float* zi = g_zn; const float* zc = g_zn + D1; const float* zh = g_zn + 2 * D1;

    // dechunk: EMA over chunks, upsample to the latest chunk, STE value (c + (1 - c)), truncate to D0, + resid(xh)
    for (int j = 0; j < L; j++) {
        const float P = g_p[g_sel[j]];
        float* zb = g_zbar + (size_t)j * D0;
        const float* zj = zh + (size_t)j * D1;
        if (j == 0) { for (int i = 0; i < D0; i += 4) st(zb + i, splat(P) * ld(zj + i)); }
        else { const float* zp = zb - D0; for (int i = 0; i < D0; i += 4) st(zb + i, splat(P) * ld(zj + i) + splat(1.0f - P) * ld(zp + i)); }
    }
    linear(g_xh, NT, N.resid, g_t);
    int ci = -1;
    for (int t = 0; t < NT; t++) {
        ci += g_keep[t];
        const float c = g_keep[t] ? g_p[t] : 1.0f - g_p[t];
        const v4 ste = splat(c + (1.0f - c));
        const float* zb = g_zbar + (size_t)(ci < 0 ? 0 : ci) * D0;
        float* y = g_x + (size_t)g_order[t] * D0;
        const float* rr = g_t + (size_t)t * D0;
        for (int i = 0; i < D0; i += 4) st(y + i, ld(zb + i) * ste + ld(rr + i));
    }
    for (int i = 0; i < N_DEC; i++) conv_block(N.dec[i], g_x);
    rmsnorm(g_x, NT, D0, N.dec_norm, g_n);
    float hin[D0 + 2 * D1];
    for (int i = 0; i < D0; i++) hin[i] = 0;
    for (int t = 0; t < NT; t++) for (int i = 0; i < D0; i++) hin[i] += g_n[(size_t)t * D0 + i];
    for (int i = 0; i < D0; i++) hin[i] /= (float)NT;
    std::memcpy(hin + D0, zi, D1 * sizeof(float)); std::memcpy(hin + D0 + D1, zc, D1 * sizeof(float));
#if WINDOW
    temporal(hin, out);
#else
    float h1[256];
    linear(hin, 1, N.head0, h1); gelu_inplace(h1, 256); linear(h1, 1, N.head2, out);
#endif
}

// ------------------------------------------------------------------------------------------------ state
double R_ci[9];            // IMU -> camera
float fx_rel = 0.37f;
double Rw[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pw[3], bias[3];
double t_prev; long frame_no = 0;
float imu_prev[60], imu_cur[60];
bool ready = false;

const char* find_key(const char* json, uint32_t size, const char* key) {
    size_t k = std::strlen(key);
    for (const char* s = json; s + k <= json + size; s++) if (std::memcmp(s, key, k) == 0) return s + k;
    return nullptr;
}
const char* read_number(const char* s, const char* end, double* out) {
    while (s < end && !((*s >= '0' && *s <= '9') || *s == '-' || *s == '+' || *s == '.')) s++;
    if (s >= end) return nullptr;
    char* stop; *out = std::strtod(s, &stop); return stop;
}

void exp_so3(const double w[3], double R[9]) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    const double a = th < 1e-12 ? 1.0 : std::sin(th) / th, b = th < 1e-12 ? 0.5 : (1 - std::cos(th)) / (th * th);
    double K2[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s = 0; for (int l = 0; l < 3; l++) s += K[3 * i + l] * K[3 * l + j]; K2[3 * i + j] = s; }
    for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
}
void mat_quat(const double R[9], double q[4]) {   // (x, y, z, w)
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0) { const double s = 2 * std::sqrt(tr + 1); q[3] = 0.25 * s; q[0] = (R[7] - R[5]) / s; q[1] = (R[2] - R[6]) / s; q[2] = (R[3] - R[1]) / s; }
    else if (R[0] > R[4] && R[0] > R[8]) { const double s = 2 * std::sqrt(1 + R[0] - R[4] - R[8]); q[3] = (R[7] - R[5]) / s; q[0] = 0.25 * s; q[1] = (R[1] + R[3]) / s; q[2] = (R[2] + R[6]) / s; }
    else if (R[4] > R[8]) { const double s = 2 * std::sqrt(1 + R[4] - R[0] - R[8]); q[3] = (R[2] - R[6]) / s; q[0] = (R[1] + R[3]) / s; q[1] = 0.25 * s; q[2] = (R[5] + R[7]) / s; }
    else { const double s = 2 * std::sqrt(1 + R[8] - R[0] - R[4]); q[3] = (R[3] - R[1]) / s; q[0] = (R[2] + R[6]) / s; q[1] = (R[5] + R[7]) / s; q[2] = 0.25 * s; }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int i = 0; i < 4; i++) q[i] /= n;
}

void take_frame(const uint8_t* frame, uint8_t* dst) {   // green, 2x2 average with rounding, 240x320 -> 120x160
    for (int y = 0; y < IH; y++)
        for (int x = 0; x < IW; x++) {
            const uint8_t* a = frame + ((size_t)(2 * y) * 320 + 2 * x) * 3 + 1;
            const uint8_t* b = a + 320 * 3;
            dst[y * IW + x] = (uint8_t)((a[0] + a[3] + b[0] + b[3] + 2) >> 2);
        }
}
void take_imu(const double* imu, int n, float* dst) {   // last 10 rows (zero-padded in front): a / 9.81, g
    std::memset(dst, 0, 60 * sizeof(float));
    const int m = n < 10 ? n : 10;
    for (int r = 0; r < m; r++) {
        const double* row = imu + (size_t)(n - m + r) * 7;
        float* d = dst + (size_t)(10 - m + r) * 6;
        for (int i = 0; i < 3; i++) { d[i] = (float)(row[1 + i] / 9.81); d[3 + i] = (float)row[4 + i]; }
    }
}
void write_out(double* out, const double v[3], const double w[3], const double dR[9]) {
    double q[4]; mat_quat(Rw, q);
    out[0] = pw[0]; out[1] = pw[1]; out[2] = pw[2]; out[3] = q[0]; out[4] = q[1]; out[5] = q[2]; out[6] = q[3];
    for (int i = 0; i < 3; i++) {   // twist in the current camera axes: dR^T v, rotation rate unchanged
        out[7 + i] = dR[i] * v[0] + dR[3 + i] * v[1] + dR[6 + i] * v[2];
        out[10 + i] = w[i];
    }
    for (int i = 0; i < 13; i++) if (!std::isfinite(out[i])) out[i] = (i == 6) ? 1.0 : 0.0;
}
}  // namespace

int32_t abi_version() { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t size) { return std::malloc(size ? size : 1); }

int32_t init(const char* json, uint32_t size) {
#ifndef __wasm__
    if (!WB) {
        const char* path = std::getenv("VIT_WEIGHTS");
        FILE* f = path ? std::fopen(path, "rb") : nullptr;
        if (!f) { std::fprintf(stderr, "set VIT_WEIGHTS to weights.bin\n"); return VIOBENCH_STATUS_ERROR; }
        WB = (float*)std::malloc((size_t)N_WEIGHTS * sizeof(float));
        if (std::fread(WB, sizeof(float), N_WEIGHTS, f) != (size_t)N_WEIGHTS) { std::fclose(f); return VIOBENCH_STATUS_ERROR; }
        std::fclose(f);
    }
#endif
    if (!load_net()) { std::fprintf(stderr, "weights size mismatch\n"); return VIOBENCH_STATUS_ERROR; }
    for (int t = 0; t < NT; t++) { const int r = t / GW, c = t % GW; g_order[t] = r * GW + (r % 2 == 0 ? c : GW - 1 - c); }
    double T[16];
    const char* s = find_key(json, size, "\"T_cam_imu\"");
    bool ok = s != nullptr;
    for (int k = 0; ok && k < 16; k++) { s = read_number(s, json + size, &T[k]); ok = s != nullptr; }
    if (!ok) for (int i = 0; i < 16; i++) T[i] = (i % 5 == 0) ? 1.0 : 0.0;
    const int idx[9] = {0, 1, 2, 4, 5, 6, 8, 9, 10};
    for (int i = 0; i < 9; i++) R_ci[i] = T[idx[i]];
    double fx = 0, width = 0;
    s = find_key(json, size, "\"fx\""); if (s) read_number(s, json + size, &fx);
    s = find_key(json, size, "\"width\""); if (s) read_number(s, json + size, &width);
    fx_rel = (fx > 0 && width > 0) ? (float)(fx / width) : 0.37f;
    for (int i = 0; i < 9; i++) Rw[i] = (i % 4 == 0) ? 1.0 : 0.0;
    pw[0] = pw[1] = pw[2] = 0; bias[0] = bias[1] = bias[2] = 0; frame_no = 0; ready = false;
#if WINDOW
    g_nring = 0;
#endif
    return VIOBENCH_STATUS_OK;
}

int32_t step(double t, const uint8_t* frame, const double* imu, int32_t n, double* out) {
    take_frame(frame, g_cur);
    std::memcpy(imu_prev, imu_cur, sizeof imu_cur);
    take_imu(imu, n, imu_cur);
    const double zero[3] = {0, 0, 0}, I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!ready) {
        ready = true; t_prev = t; std::memcpy(g_prev, g_cur, sizeof g_cur);
        write_out(out, zero, zero, I);
        return VIOBENCH_STATUS_OK;
    }
    // jointly normalized pair (mean, unbiased std + 1)
    double sum = 0, sq = 0;
    for (int i = 0; i < IH * IW; i++) { sum += g_prev[i] + g_cur[i]; sq += (double)g_prev[i] * g_prev[i] + (double)g_cur[i] * g_cur[i]; }
    const double cnt = 2.0 * IH * IW, mean = sum / cnt;
    const double sd = std::sqrt(std::max((sq - cnt * mean * mean) / (cnt - 1), 0.0)) + 1.0;
    const float fm = (float)mean, fs = (float)(1.0 / sd);
    for (int i = 0; i < IH * IW; i++) { g_img[i] = ((float)g_prev[i] - fm) * fs; g_img[IH * IW + i] = ((float)g_cur[i] - fm) * fs; }
    float feat[121];
    std::memcpy(feat, imu_prev, 60 * sizeof(float)); std::memcpy(feat + 60, imu_cur, 60 * sizeof(float));
    feat[120] = (fx_rel - 0.37f) * 10.0f;
    float o[6];
    forward(feat, o);
    double v[3] = {o[0], o[1], o[2]}, w[3] = {o[3], o[4], o[5]};
    for (int i = 0; i < 3; i++) { if (!std::isfinite(v[i])) v[i] = 0; if (!std::isfinite(w[i])) w[i] = 0; }
    const double dt = (t - t_prev) > 0 ? (t - t_prev) : 0.05;
#if ROT_SRC != 0
    double gb[3] = {0, 0, 0};
    for (int r = 0; r < 10; r++) for (int i = 0; i < 3; i++) gb[i] += imu_cur[r * 6 + 3 + i] * 0.1;
    double gc[3];
    for (int i = 0; i < 3; i++) gc[i] = R_ci[3 * i] * gb[0] + R_ci[3 * i + 1] * gb[1] + R_ci[3 * i + 2] * gb[2];
#if ROT_SRC == 2
    const double gain = TAU_B > 0 ? dt / TAU_B : 1.0 / (double)(frame_no + 1);   // TAU_B <= 0: running mean
    for (int i = 0; i < 3; i++) { bias[i] += gain * ((gc[i] - w[i]) - bias[i]); w[i] = gc[i] - bias[i]; }
#else
    for (int i = 0; i < 3; i++) w[i] = gc[i];
#endif
#endif
    // p_k = p_{k-1} + R_{k-1} v dt; R_k = R_{k-1} Exp(w dt)
    for (int i = 0; i < 3; i++) pw[i] += (Rw[3 * i] * v[0] + Rw[3 * i + 1] * v[1] + Rw[3 * i + 2] * v[2]) * dt;
    double wd[3] = {w[0] * dt, w[1] * dt, w[2] * dt}, dR[9], Rn[9];
    exp_so3(wd, dR);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s2 = 0; for (int l = 0; l < 3; l++) s2 += Rw[3 * i + l] * dR[3 * l + j]; Rn[3 * i + j] = s2; }
    std::memcpy(Rw, Rn, sizeof Rn);
    write_out(out, v, w, dR);
    std::memcpy(g_prev, g_cur, sizeof g_cur); t_prev = t;
    frame_no++;
    return VIOBENCH_STATUS_OK;
}

#ifdef VIT_DUMP
// Host debug entry: run the network on given inputs (used by tests/compare.py through a tiny main).
extern "C" void vit_forward(const uint8_t* prev, const uint8_t* cur, const float* feat, float out[6]) {
    double sum = 0, sq = 0;
    for (int i = 0; i < IH * IW; i++) { sum += prev[i] + cur[i]; sq += (double)prev[i] * prev[i] + (double)cur[i] * cur[i]; }
    const double cnt = 2.0 * IH * IW, mean = sum / cnt;
    const double sd = std::sqrt(std::max((sq - cnt * mean * mean) / (cnt - 1), 0.0)) + 1.0;
    for (int i = 0; i < IH * IW; i++) { g_img[i] = (float)((prev[i] - mean) / sd); g_img[IH * IW + i] = (float)((cur[i] - mean) / sd); }
    forward(feat, out);
}
#endif
