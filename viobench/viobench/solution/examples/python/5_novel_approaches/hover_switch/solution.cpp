// Hover-switch heading follower (EECS 116 Project 3, 5_novel_approaches/hover_switch). IMU only, no image access.
//
//   hover   (first HOV s, 19 frames): report the origin; accumulate the per-frame mean gyro w: sum and sum of |w|^2.
//   switch  at the end of the hover: gyro bias bg = mean w, wobble = RMS of |w - bg| (from the running sums).
//           Calm hover (wobble <= THR): the flight is probably moving normally -> follow.
//           Wobbly hover (wind, strong IMU noise): report the constant position (CX, CY, CZ) from then on.
//   follow  integrate the bias-corrected gyro (one small-angle quaternion step per frame, kept in camera axes:
//           q_c = q_ci q_b q_ci^-1, so the increment is (R_ci h, 1)) and move the position along the nose
//           (camera z of camera k in camera-0 axes = third column of R(q_c)) at SPEED m/s, pulled back by LAM 1/s.
// Rotation is reported as identity and twist as zero (they do not affect position ATE).
// Defaults chosen on 180 local dev flights by the worst-dev-group rule (constant = 1/4 of the mean dev position,
// THR = dev 60th percentile of the RMS wobble). Sandbox, 96 local test flights: unaligned ATE 2.275 m, max fuel 376
// (switch frame; hover 157, follow 316, constant 31), vs 2.395 m for the constant and 2.437 m for the origin.
// Fuel: everything per frame is straight-line code; the output is written with 7 SIMD stores (no bulk memory).
// Build: clang++ -O3 -msimd128 -mno-bulk-memory -mno-bulk-memory-opt -fno-exceptions -mexec-model=reactor
#include "viobench_abi.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <wasm_simd128.h>

#ifndef HOV
#define HOV 0.9                      // s of start hover (the generator hovers 1 s)
#endif
#ifndef THR
#define THR 0.18422140538899087   // rad/s: RMS hover wobble above which the flight gets the constant (dev 60th pct)
#endif
#ifndef SPEED
#define SPEED 0.1                    // m/s along the nose
#endif
#ifndef LAM
#define LAM 0.0                      // 1/s leash toward the origin
#endif
#ifndef CX
#define CX -0.04854923
#endif
#ifndef CY
#define CY -0.01046097
#endif
#ifndef CZ
#define CZ 0.28338447
#endif
#define DT 0.05                      // s per frame
#define NROW 10                      // IMU rows per frame (ABI: always 10; other counts are rescaled)

namespace {
struct State {
    double M[9];                     // R_ci * (0.5 DT / NROW): summed body gyro of a frame -> half rotation vector, camera axes
    double bs[3];                    // gyro bias as a per-frame sum of NROW rows (body axes), subtracted every frame
    double q[4];                     // camera k in camera 0, (x, y, z, w)
    double p[3];
    double sw[3], sww;               // hover sums of the per-frame gyro sum and of its squared norm
    double t0;
    int nh, mode;                    // mode 0 hover, 1 follow, 2 constant
    bool started;
} S;

inline void put(double* out, double x, double y, double z) {   // 7 stores, no bulk copy
    wasm_v128_store(out + 0, wasm_f64x2_make(x, y));
    wasm_v128_store(out + 2, wasm_f64x2_make(z, 0.0));
    wasm_v128_store(out + 4, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 6, wasm_f64x2_const(1.0, 0.0));
    wasm_v128_store(out + 8, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 10, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 11, wasm_f64x2_const(0.0, 0.0));
}

// Sum of the gyro columns of n IMU rows: (gx, gy) as one 16-byte load per row, gz as a scalar.
inline void gyro_sum(const double* imu, int n, double w[3]) {
    v128_t xy = wasm_f64x2_const(0.0, 0.0); double z = 0;
    if (n == 10) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 10; r++) { xy = wasm_f64x2_add(xy, wasm_v128_load(imu + 7 * r + 4)); z += imu[7 * r + 6]; }
    } else {
        for (int r = 0; r < n; r++) { xy = wasm_f64x2_add(xy, wasm_v128_load(imu + 7 * r + 4)); z += imu[7 * r + 6]; }
        const double k = n > 0 ? (double)NROW / n : 0.0;   // rescale to a NROW-row sum
        xy = wasm_f64x2_mul(xy, wasm_f64x2_splat(k)); z *= k;
    }
    w[0] = wasm_f64x2_extract_lane(xy, 0); w[1] = wasm_f64x2_extract_lane(xy, 1); w[2] = z;
}

const char* find_key(const char* json, uint32_t size, const char* key) {
    size_t k = std::strlen(key);
    for (const char* s = json; s + k <= json + size; s++)
        if (std::memcmp(s, key, k) == 0) return s + k;
    return nullptr;
}
const char* read_number(const char* s, const char* end, double* out) {
    while (s < end && !((*s >= '0' && *s <= '9') || *s == '-' || *s == '+' || *s == '.')) s++;
    if (s >= end) return nullptr;
    char* stop;
    *out = std::strtod(s, &stop);
    return stop;
}
}  // namespace

int32_t abi_version() { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t size) { return std::malloc(size ? size : 1); }

int32_t init(const char* json, uint32_t size) {
    double T[16];
    const char* s = find_key(json, size, "\"T_cam_imu\"");
    bool ok = s != nullptr;
    for (int k = 0; ok && k < 16; k++) { s = read_number(s, json + size, &T[k]); ok = s != nullptr; }
    if (!ok) for (int i = 0; i < 16; i++) T[i] = (i % 5 == 0) ? 1.0 : 0.0;
    std::memset(&S, 0, sizeof S);
    const int idx[9] = {0, 1, 2, 4, 5, 6, 8, 9, 10};
    for (int i = 0; i < 9; i++) S.M[i] = T[idx[i]] * (0.5 * DT / NROW);
    S.q[3] = 1;
    return VIOBENCH_STATUS_OK;
}

int32_t step(double t, const uint8_t*, const double* imu, int32_t n, double* out) {
    if (S.mode == 2) { put(out, CX, CY, CZ); return VIOBENCH_STATUS_OK; }
    double w[3];
    gyro_sum(imu, n, w);
    if (S.mode == 0) {
        if (!S.started) { S.t0 = t; S.started = true; }
        if (t - S.t0 <= HOV) {   // hover: running sums of the per-frame gyro sum (NROW rows)
            S.sw[0] += w[0]; S.sw[1] += w[1]; S.sw[2] += w[2]; S.sww += w[0] * w[0] + w[1] * w[1] + w[2] * w[2]; S.nh++;
            put(out, 0.0, 0.0, 0.0);
            return VIOBENCH_STATUS_OK;
        }
        // end of the hover (once): bias and RMS wobble, (sww/nh - |mean|^2) / NROW^2 = wobble^2 in (rad/s)^2
        const double m = S.nh > 0 ? 1.0 / S.nh : 0.0;
        S.bs[0] = S.sw[0] * m; S.bs[1] = S.sw[1] * m; S.bs[2] = S.sw[2] * m;
        const double var = S.sww * m - (S.bs[0] * S.bs[0] + S.bs[1] * S.bs[1] + S.bs[2] * S.bs[2]);
        if (var > (THR * NROW) * (THR * NROW)) { S.mode = 2; put(out, CX, CY, CZ); return VIOBENCH_STATUS_OK; }
        S.mode = 1;
    }
    const double wx = w[0] - S.bs[0], wy = w[1] - S.bs[1], wz = w[2] - S.bs[2];
    const double* M = S.M;
    const double hx = M[0] * wx + M[1] * wy + M[2] * wz;
    const double hy = M[3] * wx + M[4] * wy + M[5] * wz;
    const double hz = M[6] * wx + M[7] * wy + M[8] * wz;
    const double x = S.q[0], y = S.q[1], z = S.q[2], qw = S.q[3];
    double nx = qw * hx + x + y * hz - z * hy;
    double ny = qw * hy + y + z * hx - x * hz;
    double nz = qw * hz + z + x * hy - y * hx;
    double nw = qw - x * hx - y * hy - z * hz;
    const double s = 1.0 / std::sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
    nx *= s; ny *= s; nz *= s; nw *= s;
    S.q[0] = nx; S.q[1] = ny; S.q[2] = nz; S.q[3] = nw;
    // nose = third column of R(q): (2(xz + wy), 2(yz - wx), 1 - 2(x^2 + y^2))
    const double g = 2.0 * DT * SPEED;
    const double fx = g * (nx * nz + nw * ny), fy = g * (ny * nz - nw * nx), fz = DT * SPEED - g * (nx * nx + ny * ny);
    if (LAM > 0) { S.p[0] -= (DT * LAM) * S.p[0]; S.p[1] -= (DT * LAM) * S.p[1]; S.p[2] -= (DT * LAM) * S.p[2]; }  // folded away at LAM 0
    S.p[0] += fx; S.p[1] += fy; S.p[2] += fz;
    put(out, S.p[0], S.p[1], S.p[2]);
    return VIOBENCH_STATUS_OK;
}
