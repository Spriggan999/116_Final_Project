// enc_kernel.h: fuel-lean wasm SIMD inference ops for the student encoders (encstudent, 2026-12-04).
//
// Fuel model (measured, see ../fuel/FUEL.md): 1 fuel per wasm instruction, local.get / const / load each count. So the ops are
// written to (1) keep the input vectors of one output pixel in locals (1 instruction per use), (2) take weights from
// `static const` arrays at constant offsets inside fully unrolled loops, which LLVM folds into v128.const immediates
// (1 instruction instead of local.get + v128.load), (3) keep accumulators on the wasm value stack (expression chains).
// Every op is a template over the layer shape and must be inlined into a caller that passes the constant weight arrays.
//
// Layout: feature maps are HWC with a 1-pixel zero border (never rewritten -> no padding pass, no memcpy), channels padded to
// 8 (int16) / 16 (int8) / 4 (f32). A "row op" writes one output row; the network executor slices rows over frames.
//
// Precisions
//   i16 : int16 activations x int16 weights, i32 accumulators, i32x4.dot_i16x8_s (8 MACs per instruction). Plain SIMD128.
//   i8r : int8 weights x unsigned 7-bit activations (0..127, stored as bytes), i32x4.relaxed_dot_i8x16_i7x16_add_s (16 MACs
//         per instruction). Needs -mrelaxed-simd; deterministic because the 7-bit operand never has its top bit set.
//   f32 : f32x4 mul + add (reference variant).
// Forms
//   A ("in-vec")    : one kernel row = a contiguous run of K*Cin values, dotted with one output channel's weights; the 4 lanes
//                     of 4 output channels are reduced together (hsum4). Best for 3x3 convs with Cin >= 16.
//   B ("pair/quad") : 2 (i16) or 4 (i8r) consecutive inputs are splatted across the vector, the weights of 4 output channels
//                     are interleaved, so each i32 lane is one output channel: no horizontal sum. Best for 1x1 convs and stems.
// Requantisation: out = clamp((acc + bias') >> shift), bias' = bias + (1 << (shift - 1)) is prepared by the exporter.
#ifndef ENC_KERNEL_H
#define ENC_KERNEL_H
#include <stdint.h>
#include <wasm_simd128.h>

#define ENC_INL static inline __attribute__((always_inline))
#define ENC_UNROLL _Pragma("clang loop unroll(full)")

// ---------------------------------------------------------------- shared helpers
ENC_INL v128_t enc_hsum4(v128_t a0, v128_t a1, v128_t a2, v128_t a3) {   // -> [sum a0, sum a1, sum a2, sum a3]
    const v128_t s0 = wasm_i32x4_add(wasm_i32x4_shuffle(a0, a1, 0, 4, 1, 5), wasm_i32x4_shuffle(a0, a1, 2, 6, 3, 7));
    const v128_t s1 = wasm_i32x4_add(wasm_i32x4_shuffle(a2, a3, 0, 4, 1, 5), wasm_i32x4_shuffle(a2, a3, 2, 6, 3, 7));
    return wasm_i32x4_add(wasm_i64x2_shuffle(s0, s1, 0, 2), wasm_i64x2_shuffle(s0, s1, 1, 3));
}
// q[COUT/4] (i32x4, already shifted) -> output pixel. OT 0: int16 clamp [lo, hi] (COUT % 8 == 0). OT 1: 7-bit bytes, ReLU (COUT % 16 == 0).
template <int COUT, int OT>
ENC_INL void enc_emit(const v128_t* q, void* out, int lo, int hi) {
    if (OT == 0) {
        ENC_UNROLL for (int o = 0; o < COUT / 8; o++) {
            v128_t y = wasm_i16x8_narrow_i32x4(q[2 * o], q[2 * o + 1]);
            y = wasm_i16x8_min(wasm_i16x8_max(y, wasm_i16x8_splat((int16_t)lo)), wasm_i16x8_splat((int16_t)hi));
            wasm_v128_store((int16_t*)out + 8 * o, y);
        }
    } else {
        ENC_UNROLL for (int o = 0; o < COUT / 16; o++) {
            const v128_t y = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(q[4 * o], q[4 * o + 1]), wasm_i16x8_narrow_i32x4(q[4 * o + 2], q[4 * o + 3]));
            wasm_v128_store((int8_t*)out + 16 * o, wasm_i8x16_max(y, wasm_i8x16_splat(0)));   // signed saturation caps at 127
        }
    }
}

// ---------------------------------------------------------------- i16, form A
// in: top-left tap of the first output pixel; rs: input row stride (elements); step: stride * Cin (elements).
// W: [COUT][KH][NV*8] int16 (run of K*Cin values per kernel row, zero padded); B: [COUT] int32 (rounding included).
template <int KH, int NV, int COUT, int OT>
ENC_INL void enc_convA16_row(const int16_t* in, int rs, int step, const int16_t* W, const int32_t* B, int shift, int lo, int hi,
                             void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out = (char*)out + ostep) {
        v128_t v[KH * NV];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NV; k++) v[ky * NV + k] = wasm_v128_load(in + ky * rs + 8 * k);
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            v128_t a[4];
            ENC_UNROLL for (int j = 0; j < 4; j++) {
                const int16_t* w = W + (4 * g + j) * KH * NV * 8;
                v128_t s = wasm_i32x4_dot_i16x8(v[0], wasm_v128_load(w));
                ENC_UNROLL for (int k = 1; k < KH * NV; k++) s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(v[k], wasm_v128_load(w + 8 * k)));
                a[j] = s;
            }
            q[g] = wasm_i32x4_shr(wasm_i32x4_add(enc_hsum4(a[0], a[1], a[2], a[3]), wasm_v128_load(B + 4 * g)), shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
// ---------------------------------------------------------------- i16, form B
// One kernel row = NP pairs of consecutive int16 inputs. W: [COUT/4][KH*NP][8] = (w[o0][2k], w[o0][2k+1], w[o1][2k], ...).
template <int KH, int NP, int COUT, int OT>
ENC_INL void enc_convB16_row(const int16_t* in, int rs, int step, const int16_t* W, const int32_t* B, int shift, int lo, int hi,
                             void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out = (char*)out + ostep) {
        v128_t p[KH * NP];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NP; k++) p[ky * NP + k] = wasm_v128_load32_splat(in + ky * rs + 2 * k);
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            const int16_t* w = W + g * KH * NP * 8;
            v128_t s = wasm_v128_load(B + 4 * g);
            ENC_UNROLL for (int k = 0; k < KH * NP; k++) s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(p[k], wasm_v128_load(w + 8 * k)));
            q[g] = wasm_i32x4_shr(s, shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
// form B over an arbitrary list of input rows (stems: KH kernel rows of the current frame followed by KH rows of the previous
// frame, each its own buffer -> two frames are stacked without copying). rows[r] points at the first pair of output pixel 0.
// W: [COUT/4][NR*NP][8].
template <int NR, int NP, int COUT, int OT>
ENC_INL void enc_convB16_rows(const int16_t* const* rows, int step, const int16_t* W, const int32_t* B, int shift, int lo, int hi,
                              void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, out = (char*)out + ostep) {
        v128_t p[NR * NP];
        ENC_UNROLL for (int r = 0; r < NR; r++) ENC_UNROLL for (int k = 0; k < NP; k++) p[r * NP + k] = wasm_v128_load32_splat(rows[r] + x * step + 2 * k);
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            const int16_t* w = W + g * NR * NP * 8;
            v128_t s = wasm_v128_load(B + 4 * g);
            ENC_UNROLL for (int k = 0; k < NR * NP; k++) s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(p[k], wasm_v128_load(w + 8 * k)));
            q[g] = wasm_i32x4_shr(s, shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
// ---------------------------------------------------------------- plain-SIMD128 fallback for the i8r convolutions
// Same integers as enc_convB8_row (7-bit byte activations, int8-valued weights), without relaxed SIMD: pairs of bytes are
// widened to int16 and use i32x4.dot_i16x8_s. W: the int8 weights stored as int16 in form-B pair layout [COUT/4][KH*NP][8].
template <int KH, int NP, int COUT, int OT>
ENC_INL void enc_convB8p_row(const uint8_t* in, int rs, int step, const int16_t* W, const int32_t* B, int shift, int lo, int hi,
                             void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out = (char*)out + ostep) {
        v128_t p[KH * NP];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NP; k++) p[ky * NP + k] = wasm_u16x8_extend_low_u8x16(wasm_v128_load16_splat(in + ky * rs + 2 * k));
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            const int16_t* w = W + g * KH * NP * 8;
            v128_t s = wasm_v128_load(B + 4 * g);
            ENC_UNROLL for (int k = 0; k < KH * NP; k++) s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(p[k], wasm_v128_load(w + 8 * k)));
            q[g] = wasm_i32x4_shr(s, shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
// ---------------------------------------------------------------- i16 depthwise 3x3 (Q15 weights, 16-bit accumulators)
// out = clamp((bias + sum_t q15mulr(in_t, w_t)) << shl). W: [9][C] int16 (Q15), B: [C] int16. step = stride * C.
template <int C>
ENC_INL void enc_dw16_row(const int16_t* in, int rs, int step, const int16_t* W, const int16_t* B, int shl, int lo, int hi,
                          int16_t* out, int n) {
    for (int x = 0; x < n; x++, in += step, out += C) {
        ENC_UNROLL for (int c = 0; c < C; c += 8) {
            v128_t s = wasm_v128_load(B + c);
            ENC_UNROLL for (int t = 0; t < 9; t++)
                s = wasm_i16x8_add_sat(s, wasm_i16x8_q15mulr_sat(wasm_v128_load(in + (t / 3) * rs + (t % 3) * C + c), wasm_v128_load(W + t * C + c)));
            if (shl) s = wasm_i16x8_shl(s, shl);
            wasm_v128_store(out + c, wasm_i16x8_min(wasm_i16x8_max(s, wasm_i16x8_splat((int16_t)lo)), wasm_i16x8_splat((int16_t)hi)));
        }
    }
}

#ifdef __wasm_relaxed_simd__
// ---------------------------------------------------------------- i8r, form A
// in: 7-bit activations (bytes). W: [COUT][KH][NV*16] int8. B: [COUT] int32.
template <int KH, int NV, int COUT, int OT>
ENC_INL void enc_convA8_row(const uint8_t* in, int rs, int step, const int8_t* W, const int32_t* B, int shift, int lo, int hi,
                            void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out = (char*)out + ostep) {
        v128_t v[KH * NV];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NV; k++) v[ky * NV + k] = wasm_v128_load(in + ky * rs + 16 * k);
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            v128_t a[4];
            ENC_UNROLL for (int j = 0; j < 4; j++) {
                const int8_t* w = W + (4 * g + j) * KH * NV * 16;
                v128_t s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(w), v[0], wasm_i32x4_const(0, 0, 0, 0));
                ENC_UNROLL for (int k = 1; k < KH * NV; k++) s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(w + 16 * k), v[k], s);
                a[j] = s;
            }
            q[g] = wasm_i32x4_shr(wasm_i32x4_add(enc_hsum4(a[0], a[1], a[2], a[3]), wasm_v128_load(B + 4 * g)), shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
// ---------------------------------------------------------------- i8r, form B
// One kernel row = NQ quads of consecutive bytes. W: [COUT/4][KH*NQ][16] = (w[o0][4k..4k+3], w[o1][4k..], w[o2].., w[o3]..).
template <int KH, int NQ, int COUT, int OT>
ENC_INL void enc_convB8_row(const uint8_t* in, int rs, int step, const int8_t* W, const int32_t* B, int shift, int lo, int hi,
                            void* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out = (char*)out + ostep) {
        v128_t p[KH * NQ];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NQ; k++) p[ky * NQ + k] = wasm_v128_load32_splat(in + ky * rs + 4 * k);
        v128_t q[COUT / 4];
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            const int8_t* w = W + g * KH * NQ * 16;
            v128_t s = wasm_v128_load(B + 4 * g);
            ENC_UNROLL for (int k = 0; k < KH * NQ; k++) s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(wasm_v128_load(w + 16 * k), p[k], s);
            q[g] = wasm_i32x4_shr(s, shift);
        }
        enc_emit<COUT, OT>(q, out, lo, hi);
    }
}
#endif
// ---------------------------------------------------------------- i8 depthwise 3x3 (exact, 16-bit accumulators; plain SIMD128)
// out = relu(sat8((bias + sum_t in_t * w_t) >> shift)). W: [9][C] int8, B: [C] int16 (rounding included).
// The exporter guarantees sum|w| * 127 + |bias| <= 32767.
template <int C>
ENC_INL void enc_dw8_row(const uint8_t* in, int rs, int step, const int8_t* W, const int16_t* B, int shift, uint8_t* out, int n) {
    for (int x = 0; x < n; x++, in += step, out += C) {
        ENC_UNROLL for (int c = 0; c < C; c += 16) {
            v128_t l = wasm_v128_load(B + c), h = wasm_v128_load(B + c + 8);
            ENC_UNROLL for (int t = 0; t < 9; t++) {
                const v128_t a = wasm_v128_load(in + (t / 3) * rs + (t % 3) * C + c), w = wasm_v128_load(W + t * C + c);
                l = wasm_i16x8_add(l, wasm_i16x8_extmul_low_i8x16(a, w)); h = wasm_i16x8_add(h, wasm_i16x8_extmul_high_i8x16(a, w));
            }
            const v128_t y = wasm_i8x16_narrow_i16x8(wasm_i16x8_shr(l, shift), wasm_i16x8_shr(h, shift));
            wasm_v128_store(out + c, wasm_i8x16_max(y, wasm_i8x16_splat(0)));
        }
    }
}

// ---------------------------------------------------------------- f32, form B (4 output channels per vector)
// W: [COUT/4][KH*NS][4] floats (NS = K*Cin scalars per kernel row), B: [COUT]. relu: clamp at 0.
template <int KH, int NS, int COUT>
ENC_INL void enc_convBf_row(const float* in, int rs, int step, const float* W, const float* B, bool relu, float* out, int ostep, int n) {
    for (int x = 0; x < n; x++, in += step, out += ostep) {
        v128_t p[KH * NS];
        ENC_UNROLL for (int ky = 0; ky < KH; ky++) ENC_UNROLL for (int k = 0; k < NS; k++) p[ky * NS + k] = wasm_v128_load32_splat(in + ky * rs + k);
        ENC_UNROLL for (int g = 0; g < COUT / 4; g++) {
            const float* w = W + g * KH * NS * 4;
            v128_t s = wasm_v128_load(B + 4 * g);
            ENC_UNROLL for (int k = 0; k < KH * NS; k++) s = wasm_f32x4_add(s, wasm_f32x4_mul(p[k], wasm_v128_load(w + 4 * k)));
            wasm_v128_store(out + 4 * g, relu ? wasm_f32x4_pmax(s, wasm_f32x4_const(0, 0, 0, 0)) : s);
        }
    }
}
template <int C>
ENC_INL void enc_dwf_row(const float* in, int rs, int step, const float* W, const float* B, bool relu, float* out, int n) {
    for (int x = 0; x < n; x++, in += step, out += C) {
        ENC_UNROLL for (int c = 0; c < C; c += 4) {
            v128_t s = wasm_v128_load(B + c);
            ENC_UNROLL for (int t = 0; t < 9; t++) s = wasm_f32x4_add(s, wasm_f32x4_mul(wasm_v128_load(in + (t / 3) * rs + (t % 3) * C + c), wasm_v128_load(W + t * C + c)));
            wasm_v128_store(out + c, relu ? wasm_f32x4_pmax(s, wasm_f32x4_const(0, 0, 0, 0)) : s);
        }
    }
}

// ---------------------------------------------------------------- pooling, upsampling, activation, add (per output row)
// TB: bytes per element (1: 7-bit bytes, 2: int16). CB = C * TB must be a multiple of 16.
template <int CB, int TB>
ENC_INL void enc_maxpool2_row(const void* in_, int rsb, void* out_, int n) {   // rsb: input row stride in BYTES
    const char* in = (const char*)in_; char* out = (char*)out_;
    for (int x = 0; x < n; x++, in += 2 * CB, out += CB)
        ENC_UNROLL for (int c = 0; c < CB; c += 16) {
            const v128_t a = wasm_v128_load(in + c), b = wasm_v128_load(in + CB + c), d = wasm_v128_load(in + rsb + c), e = wasm_v128_load(in + rsb + CB + c);
            wasm_v128_store(out + c, TB == 2 ? wasm_i16x8_max(wasm_i16x8_max(a, b), wasm_i16x8_max(d, e)) : wasm_u8x16_max(wasm_u8x16_max(a, b), wasm_u8x16_max(d, e)));
        }
}
template <int CB, int TB>
ENC_INL void enc_avgpool2_row(const void* in_, int rsb, void* out_, int n) {   // i16: (a+b+d+e+2)>>2; bytes: avgr(avgr(a,b), avgr(d,e))
    const char* in = (const char*)in_; char* out = (char*)out_;
    for (int x = 0; x < n; x++, in += 2 * CB, out += CB)
        ENC_UNROLL for (int c = 0; c < CB; c += 16) {
            const v128_t a = wasm_v128_load(in + c), b = wasm_v128_load(in + CB + c), d = wasm_v128_load(in + rsb + c), e = wasm_v128_load(in + rsb + CB + c);
            wasm_v128_store(out + c, TB == 2 ? wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(wasm_i16x8_add(a, b), wasm_i16x8_add(d, e)), wasm_i16x8_splat(2)), 2)
                                             : wasm_u8x16_avgr(wasm_u8x16_avgr(a, b), wasm_u8x16_avgr(d, e)));
        }
}
// nearest x2: one input row -> two output rows (out0, out1), n input pixels
template <int CB>
ENC_INL void enc_up2_nearest_row(const void* in_, void* out0_, void* out1_, int n) {
    const char* in = (const char*)in_; char* o0 = (char*)out0_; char* o1 = (char*)out1_;
    for (int x = 0; x < n; x++, in += CB, o0 += 2 * CB, o1 += 2 * CB)
        ENC_UNROLL for (int c = 0; c < CB; c += 16) {
            const v128_t a = wasm_v128_load(in + c);
            wasm_v128_store(o0 + c, a); wasm_v128_store(o0 + CB + c, a); wasm_v128_store(o1 + c, a); wasm_v128_store(o1 + CB + c, a);
        }
}
// bilinear x2 (half-pixel centres, edge-clamped like torch align_corners=False): one OUTPUT row from input rows ra (weight 3) and rb (weight 1).
// The caller passes ra = nearer row, rb = farther row (clamped at the border); columns are clamped by replicating the border pixel
// into the zero border before the call (enc_up2_edge). int16 only: out = (9 a + 3 b + 3 c + d + 8) >> 4.
template <int C>
ENC_INL void enc_up2_bilinear_row(const int16_t* ra, const int16_t* rb, int16_t* out, int n) {   // ra/rb point at input pixel 0 (pixel -1 and n readable)
    for (int x = 0; x < n; x++, ra += C, rb += C, out += 2 * C)
        ENC_UNROLL for (int c = 0; c < C; c += 8) {
            const v128_t a = wasm_v128_load(ra + c), b = wasm_v128_load(rb + c);
            const v128_t m = wasm_i16x8_add(wasm_i16x8_add(a, wasm_i16x8_shl(a, 1)), b);                                   // 3a + b (this column)
            const v128_t al = wasm_v128_load(ra - C + c), bl = wasm_v128_load(rb - C + c), ar = wasm_v128_load(ra + C + c), br = wasm_v128_load(rb + C + c);
            const v128_t l = wasm_i16x8_add(wasm_i16x8_add(al, wasm_i16x8_shl(al, 1)), bl), r = wasm_i16x8_add(wasm_i16x8_add(ar, wasm_i16x8_shl(ar, 1)), br);
            const v128_t m3 = wasm_i16x8_add(wasm_i16x8_add(m, wasm_i16x8_shl(m, 1)), wasm_i16x8_splat(8));
            wasm_v128_store(out + c, wasm_i16x8_shr(wasm_i16x8_add(m3, l), 4));
            wasm_v128_store(out + C + c, wasm_i16x8_shr(wasm_i16x8_add(m3, r), 4));
        }
}
// hard-swish on int16 at activation scale s (one unit = 1/s): y = q15mulr(x, min(clamp(x + 3s, 0, 6s) * M, 32767)), M = floor(32767 / (6 s))
template <int C>
ENC_INL void enc_hswish16_row(const int16_t* in, int16_t* out, int s, int n) {
    const v128_t three = wasm_i16x8_splat((int16_t)(3 * s)), six = wasm_i16x8_splat((int16_t)(6 * s)), M = wasm_i16x8_splat((int16_t)(32767 / (6 * s)));
    for (int i = 0; i < n * C; i += 8) {
        const v128_t x = wasm_v128_load(in + i);
        const v128_t t = wasm_i16x8_min(wasm_i16x8_max(wasm_i16x8_add_sat(x, three), wasm_i16x8_const_splat(0)), six);
        wasm_v128_store(out + i, wasm_i16x8_q15mulr_sat(x, wasm_i16x8_mul(t, M)));
    }
}
template <int TB>
ENC_INL void enc_add_row(const void* a_, const void* b_, void* out_, int nbytes) {   // saturating residual add (i16 signed; bytes: unsigned, then min 127)
    const char* a = (const char*)a_; const char* b = (const char*)b_; char* out = (char*)out_;
    for (int i = 0; i < nbytes; i += 16)
        wasm_v128_store(out + i, TB == 2 ? wasm_i16x8_add_sat(wasm_v128_load(a + i), wasm_v128_load(b + i))
                                         : wasm_u8x16_min(wasm_u8x16_add_sat(wasm_v128_load(a + i), wasm_v128_load(b + i)), wasm_u8x16_splat(127)));
}

// ---------------------------------------------------------------- input readers: 320x240 RGB888 frame -> int16 2x2 block sums (0..1020)
// STEP 2: 160 px per row from source rows 2y, 2y+1 (every pixel used). STEP 4: 80 px per row from the central 2x2 of each 4x4 block
// (the caller passes source rows 4y+1, 4y+2). Each call writes one output row. Sources are read up to 16 bytes past the last
// needed pixel within the row; the last frame row therefore needs 16 readable bytes after it (the callers handle the last chunk).
#define ENC_Z 16   // shuffle index of a zero byte (second operand = zero vector)
// green: n output pixels, n % (STEP == 2 ? 8 : 4) == 0. out: planar int16.
template <int STEP>
ENC_INL void enc_read_green_row(const uint8_t* r0, const uint8_t* r1, int16_t* out, int n) {
    if (STEP == 2) {
        for (int x = 0; x < n; x += 8, r0 += 48, r1 += 48, out += 8) {
            v128_t s[2]; const uint8_t* r[2] = {r0, r1};
            ENC_UNROLL for (int k = 0; k < 2; k++) {
                const v128_t a = wasm_v128_load(r[k]), b = wasm_v128_load(r[k] + 16), c = wasm_v128_load(r[k] + 32);
                const v128_t t = wasm_i8x16_shuffle(a, b, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 0, 0, 0, 0, 0);
                s[k] = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(t, c, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 21, 24, 27, 30));
            }
            wasm_v128_store(out, wasm_i16x8_add(s[0], s[1]));
        }
    } else {
        for (int x = 0; x < n; x += 4, r0 += 48, r1 += 48, out += 4) {   // pixels 1,2, 5,6, 9,10, 13,14 of each 16 -> green bytes 4,7, 16,19, 28,31, 40,43
            const v128_t a = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r0 + 4), wasm_v128_load(r0 + 28), 0, 3, 12, 15, 16, 19, 28, 31, 0, 0, 0, 0, 0, 0, 0, 0));
            const v128_t b = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r1 + 4), wasm_v128_load(r1 + 28), 0, 3, 12, 15, 16, 19, 28, 31, 0, 0, 0, 0, 0, 0, 0, 0));
            wasm_v128_store64_lane(out, wasm_i16x8_add(a, b), 0);
        }
    }
}
// RGB -> (R, G, B, 0) int16 per pixel, n % 2 == 0. Reads up to 7 bytes past the last used pixel of the row.
template <int STEP>
ENC_INL void enc_read_rgb0_row(const uint8_t* r0, const uint8_t* r1, int16_t* out, int n) {
    const v128_t z = wasm_i8x16_const_splat(0);
    if (STEP == 2) {
        for (int x = 0; x < n; x += 2, r0 += 12, r1 += 12, out += 8) {
            const v128_t a = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r0), z, 0, 3, 1, 4, 2, 5, ENC_Z, ENC_Z, 6, 9, 7, 10, 8, 11, ENC_Z, ENC_Z));
            const v128_t b = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r1), z, 0, 3, 1, 4, 2, 5, ENC_Z, ENC_Z, 6, 9, 7, 10, 8, 11, ENC_Z, ENC_Z));
            wasm_v128_store(out, wasm_i16x8_add(a, b));
        }
    } else {
        const v128_t m = wasm_i16x8_const(-1, -1, -1, 0, -1, -1, -1, 0);
        for (int x = 0; x < n; x += 2, r0 += 24, r1 += 24, out += 8) {   // pixels (1,2) and (5,6) of each 8: bytes 3..8 and 15..20
            const v128_t a = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r0 + 3), wasm_v128_load(r0 + 15), 0, 3, 1, 4, 2, 5, 0, 0, 16, 19, 17, 20, 18, 21, 0, 0));
            const v128_t b = wasm_u16x8_extadd_pairwise_u8x16(wasm_i8x16_shuffle(wasm_v128_load(r1 + 3), wasm_v128_load(r1 + 15), 0, 3, 1, 4, 2, 5, 0, 0, 16, 19, 17, 20, 18, 21, 0, 0));
            wasm_v128_store(out, wasm_v128_and(wasm_i16x8_add(a, b), m));
        }
    }
}
// learned colour mix on an (R,G,B,0) row: out_c = clamp((m[c][0] R + m[c][1] G + m[c][2] B + bias') >> shift, 0, hi), NC = 1 or 2 output channels
// (interleaved). M: [NC][8] = (m0, m1, m2, 0) twice; n % 4 == 0 (two RGB0 vectors = 4 pixels per step).
template <int NC>
ENC_INL void enc_mix_row(const int16_t* in, const int16_t* M, int bias, int shift, int hi, int16_t* out, int n) {
    for (int x = 0; x < n; x += 4, in += 16, out += 4 * NC) {
        const v128_t a = wasm_v128_load(in), b = wasm_v128_load(in + 8);
        v128_t y[2];
        ENC_UNROLL for (int c = 0; c < NC; c++) {
            const v128_t m = wasm_v128_load(M + 8 * c);
            const v128_t da = wasm_i32x4_dot_i16x8(a, m), db = wasm_i32x4_dot_i16x8(b, m);          // (m0 R + m1 G, m2 B) per pixel
            const v128_t s = wasm_i32x4_add(wasm_i32x4_shuffle(da, db, 0, 2, 4, 6), wasm_i32x4_shuffle(da, db, 1, 3, 5, 7));
            y[c] = wasm_i32x4_shr(wasm_i32x4_add(s, wasm_i32x4_splat(bias)), shift);
        }
        if (NC == 1) {
            const v128_t v = wasm_i16x8_min(wasm_i16x8_max(wasm_i16x8_narrow_i32x4(y[0], y[0]), wasm_i16x8_const_splat(0)), wasm_i16x8_splat((int16_t)hi));
            wasm_v128_store64_lane(out, v, 0);
        } else {
            const v128_t v = wasm_i16x8_min(wasm_i16x8_max(wasm_i16x8_narrow_i32x4(y[0], y[1]), wasm_i16x8_const_splat(0)), wasm_i16x8_splat((int16_t)hi));
            wasm_v128_store(out, wasm_i16x8_shuffle(v, v, 0, 4, 1, 5, 2, 6, 3, 7));
        }
    }
}
#endif
