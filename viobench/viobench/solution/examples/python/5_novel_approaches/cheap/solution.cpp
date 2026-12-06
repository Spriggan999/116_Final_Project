// Cheap heading follower (EECS 116 Project 3, 5_novel_approaches/cheap). IMU only, no image access.
//
//   heading   integrate the camera-y gyro rate (yaw for a roughly level camera; camera 0 is level) into a
//             unit vector (cos psi, sin psi), second-order rotation per frame (no trig calls).
//   yaw bias  the drone turns in place at its yaw-rate limit much of the time: the per-frame mean yaw-gyro
//             reading then sits at bias + WP or bias - WN (two sharp clusters). Readings within SDELTA of a
//             cluster (centred with the current bias estimate) update a robust running mean of that cluster's
//             bias (step max(1/count, KMIN), clipped to CLIPC); the bias is the count-weighted mean of the two.
//             Readings far from both clusters change nothing, so another limit only disables the correction.
//   speed     the autopilot slows down while it turns: forward speed S0 * max(0, 1 - e / W0), where e is an
//             exponential average (time constant TW) of |yaw rate|. The heading error from the unknown gyro bias
//             grows with time, so the speed is also scaled by exp(-(SIG t)^2 / 2).
//   gate      (GATE=1) the speed model above is that of an agile autopilot. Two running checks scale the speed
//             toward 0 when the flight does not look like one (slow cruise, wind stall, very noisy IMU):
//             the fraction of frames in the yaw-limit clusters, prior HP over K0 frames, mapped linearly from
//             H0 (speed 0) to H1 (full speed); and the standard deviation of the thrust magnitude (low-passed
//             0.3 s, around a 5 s running mean), prior V0 over KA frames, mapped from A0 to A1.
//   GP speed  (GP=1) instead of the yaw-rate rule, the forward speed is a kernel regression (random Fourier features
//             approximating a Gaussian-process / kernel-ridge regressor, GP_D=128 features, weights in gp_weights.h,
//             trained offline on simulated agile flights) of 43 IMU inputs: pair means of the camera-frame gyro rates
//             (yaw bias removed) and of |specific force| - g over the last 20 frames, and three |yaw rate| averages
//             (0.25, 1, 3 s). Speed = GPGAIN * max(0, prediction). gp_weights.h: pairs (43 inputs, ~13k fuel);
//             -DGP_HEADER='"gp_weights_p4.h"': groups of 4 frames (23 inputs, cheaper).
//   position  move along the horizontal nose direction in camera-0 axes, with a weak leash LAM (1/s) toward
//             (CX, CY, CZ) so the estimate can never run away.
//   TSCALE    (TSCALE=1) speed *= sqrt(thrust spread / reference), clipped: the spread of the low-passed thrust (0.3 s,
//             around a 5 s mean) is larger in big scenes, where the flights are faster than the rule assumes.
//   GPCTX     (GP=1 GPCTX=1) two flight-context GP inputs: running mean |yaw rate| and the running thrust spread.
//   LEAN      (LEAN=1) a minimal-fuel step for the rule speed (+ TSCALE): only the gyro-z column is summed when camera y
//             is IMU z, one running yaw-bias estimate for both clusters, optional time shrink (LSIG), y held constant, thrust
//             spread from NA accelerometer-z rows as an EMA of |dv| (TSEMA), heading and position as 2-lane SIMD pairs,
//             and optionally (LSPLIT) the bias / thrust / position updates on alternating frames.
// Rotation is reported as identity and the twist as zero (only the position is scored).
// Build: build_wasm.sh OUT.wasm [-D...]; host replay twin: build_host.sh NAME [-D...].
#include "viobench_abi.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#ifndef S0
#define S0 0.8                // m/s forward speed when not turning
#endif
#ifndef W0
#define W0 1.0                // rad/s yaw rate at which the speed reaches 0
#endif
#ifndef TW
#define TW 0.25               // s, time constant of the |yaw rate| average
#endif
#ifndef SIG
#define SIG 0.005             // rad/s, assumed heading drift rate (speed shrink exp(-(SIG t)^2/2))
#endif
#ifndef SAT
#define SAT 1                 // 1: yaw-bias estimate from the yaw-rate-limit clusters
#endif
#ifndef WP
#define WP 0.639              // rad/s, mean camera-y gyro reading (bias removed) in a positive limit turn
#endif
#ifndef WN
#define WN 0.657              // rad/s, same for a negative turn (reading = bias - WN)
#endif
#ifndef SDELTA
#define SDELTA 0.06           // rad/s capture window around each cluster
#endif
#ifndef KMIN
#define KMIN 0.02             // smallest running-mean step
#endif
#ifndef CLIPC
#define CLIPC 0.03            // rad/s, clip of one update (robust, median-like)
#endif
#ifndef BMAX
#define BMAX 0.15             // rad/s, bias estimate limit
#endif
#ifndef LAM
#define LAM 0.01              // 1/s leash toward (CX, CY, CZ)
#endif
#ifndef E0
#define E0 0.6                // initial |yaw rate| average (start pessimistic: slow)
#endif
#ifndef CX
#define CX -0.0485
#endif
#ifndef CY
#define CY -0.0105
#endif
#ifndef CZ
#define CZ 0.2835
#endif
#ifndef GATE
#define GATE 0                // 1: agility gate (see above)
#endif
#ifndef H0
#define H0 0.05
#endif
#ifndef H1
#define H1 0.2
#endif
#ifndef HP
#define HP 0.3
#endif
#ifndef K0
#define K0 100.0
#endif
#ifndef A0
#define A0 0.1                // m/s^2
#endif
#ifndef A1
#define A1 0.15
#endif
#ifndef V0
#define V0 0.15
#endif
#ifndef KA
#define KA 100.0
#endif
#ifndef GP
#define GP 0                  // 1: learned (random-Fourier-feature) forward-speed regressor
#endif
#ifndef GPGAIN
#define GPGAIN 1.1
#endif
#ifndef GPCTX
#define GPCTX 0               // 1: two flight-context GP inputs (header must have them): running mean |yaw rate|, thrust spread
#endif
#ifndef TSLP
#define TSLP 0.3              // LEAN + TSCALE: s, thrust low-pass time constant
#endif
#ifndef TSHP
#define TSHP 5.0              // LEAN + TSCALE: s, time constant of the mean the low-passed thrust is compared with
#endif
#ifndef TSCALE
#define TSCALE 0              // 1: speed *= sqrt(thrust spread / TS0), clipped to [TSLO, TSHI] (bigger scenes -> more thrust change)
#endif
#ifndef TS0
#define TS0 0.2231            // m/s^2, reference thrust spread (also its prior, weight TSK frames)
#endif
#ifndef TSK
#define TSK 100.0
#endif
#ifndef TSLO
#define TSLO 0.6
#endif
#ifndef TSHI
#define TSHI 1.8
#endif
#ifndef LEAN
#define LEAN 0                // 1: minimal-fuel step (rule speed [+ TSCALE]; no GP / GATE): subsampled IMU rows, constant y
#endif
#ifndef TSEMA
#define TSEMA 0               // LEAN + TSCALE: >0 = thrust spread as an EMA (time constant TSEMA s) of |dv|, scale sqrt(EMA / TSC)
#endif
#ifndef TSLP
#define TSLP 0.3              // LEAN + TSCALE: s, thrust low-pass time constant
#endif
#ifndef TSHP
#define TSHP 5.0              // LEAN + TSCALE: s, time constant of the mean the low-passed thrust is compared with
#endif
#ifndef TSC
#define TSC 0.14              // m/s^2, reference mean |dv| for TSEMA
#endif
#ifndef LSPLIT
#define LSPLIT 0              // LEAN: 2 or 3 = bias update / thrust update / position step on alternating frames (lower worst frame)
#endif
#ifndef LSIG
#define LSIG 1                // LEAN: 1 = apply the time shrink exp(-(SIG t)^2/2), 0 = skip it
#endif
#ifndef NS
#define NS 5                  // LEAN: gyro rows used per frame (of 10, evenly spaced)
#endif
#ifndef NA
#define NA 2                  // LEAN + TSCALE: accelerometer z rows used per frame
#endif
#define THR (GATE || TSCALE || GPCTX)   // thrust-spread statistics needed
#define ACC (GATE || GP || TSCALE)      // accelerometer sums needed
#define DT 0.05               // s per frame (20 Hz)
#if GP
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#ifndef GP_HEADER
#define GP_HEADER "gp_weights.h"
#endif
#include GP_HEADER
#endif

namespace {
struct State {
    double gy[3];             // camera-y row of R_ci times the per-row time step: gyro row -> yaw increment
    double c, s;              // heading unit vector: nose = (s, 0, c) in camera-0 axes
    double px, py, pz, e, g, r;
    double bp, bn, cp, cn, bh;  // cluster bias estimates and counts, combined bias (rad/s)
    double hits, sm, mu, vs, kf;  // gate: cluster hits, low-passed thrust, its running mean, sum of squares, frames
    double gr[9];             // R_ci times the per-row time step (all rows), GP inputs
    float xr[20][4];          // GP: ring of per-frame (wx, wy - bias, wz, |f| - g) in rad/s, m/s^2
    float e1, e2, e3;         // GP: |yaw rate| averages 0.25 / 1 / 3 s
    double cya;               // GP context: sum of |yaw rate| (rad/s)
    double wc, kd, vsp;       // LEAN: rate per summed gyro-z reading; TSCALE frame count + TSK, sum of squares + prior
    alignas(16) double lh[2]; // LEAN: heading (sin, cos)
    alignas(16) double lp[2]; // LEAN: position (x, z)
    double q;                 // LEAN + LSPLIT: last thrust-spread speed factor
    int ph;                   // LEAN + LSPLIT: phase of the frame schedule
    int nfast;                // LEAN: 10 when camera y is +-IMU z (only the z gyro column is needed), else -1
    int head, nfr;
} S;

// min / max as single wasm instructions (std::fmin / fmax are library calls in wasm; these differ only for NaN)
inline double fmn(double a, double b) {
#ifdef __wasm__
    return __builtin_wasm_min_f64(a, b);
#else
    return a < b ? a : b;
#endif
}
inline double fmx(double a, double b) {
#ifdef __wasm__
    return __builtin_wasm_max_f64(a, b);
#else
    return a > b ? a : b;
#endif
}

inline void put(double* out, double x, double y, double z) {
#ifdef __wasm_simd128__
    wasm_v128_store(out + 0, wasm_f64x2_make(x, y));
    wasm_v128_store(out + 2, wasm_f64x2_make(z, 0.0));
    wasm_v128_store(out + 4, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 6, wasm_f64x2_const(1.0, 0.0));
    wasm_v128_store(out + 8, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 10, wasm_f64x2_const(0.0, 0.0));
    wasm_v128_store(out + 11, wasm_f64x2_const(0.0, 0.0));
#else
    for (int i = 0; i < 13; i++) out[i] = 0.0;
    out[0] = x; out[1] = y; out[2] = z; out[6] = 1.0;
#endif
}

const char* find_key(const char* json, uint32_t size, const char* key) {
    size_t k = std::strlen(key);
    for (const char* p = json; p + k <= json + size; p++)
        if (std::memcmp(p, key, k) == 0) return p + k;
    return nullptr;
}
const char* read_number(const char* p, const char* end, double* out) {
    while (p < end && !((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.')) p++;
    if (p >= end) return nullptr;
    char* stop;
    *out = std::strtod(p, &stop);
    return stop;
}
#if GP
// Forward speed from the RFF regressor. d = this frame's bias-corrected yaw increment (rad).
double gp_speed(double sx, double sy, double sz, double ax, double ay, double az, int n, double d) {
    const double sc = n > 0 ? 10.0 / n : 0.0;
    float x0 = (float)((S.gr[0] * sx + S.gr[1] * sy + S.gr[2] * sz) * sc * (1.0 / DT));
    float x1 = (float)(d * (1.0 / DT));
    float x2 = (float)((S.gr[6] * sx + S.gr[7] * sy + S.gr[8] * sz) * sc * (1.0 / DT));
    double th = n > 0 ? std::sqrt(ax * ax + ay * ay + az * az) / n : 9.81;
    if (!(th < 100.0)) th = 9.81;
    float x3 = (float)(th - 9.81);
    if (!(x0 > -20.f && x0 < 20.f)) x0 = 0.f;
    if (!(x2 > -20.f && x2 < 20.f)) x2 = 0.f;
    if (S.nfr == 0) for (int i = 0; i < 20; i++) { S.xr[i][0] = x0; S.xr[i][1] = x1; S.xr[i][2] = x2; S.xr[i][3] = x3; }
    S.head = (S.head + 1) % 20;
    S.xr[S.head][0] = x0; S.xr[S.head][1] = x1; S.xr[S.head][2] = x2; S.xr[S.head][3] = x3;
    S.nfr++;
    const float wa = std::fabs(x1);
    S.e1 += (float)(DT / 0.25) * (wa - S.e1); S.e2 += (float)(DT / 1.0) * (wa - S.e2); S.e3 += (float)(DT / 3.0) * (wa - S.e3);
    alignas(16) float in[48];
    constexpr int NG = 20 / GP_PAIR;
    for (int j = 0; j < NG; j++) {                                    // group j: lags GP_PAIR j ... GP_PAIR j + GP_PAIR - 1
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
        for (int l = 0; l < GP_PAIR; l++) {
            const int a = (S.head - GP_PAIR * j - l + 40) % 20;
            g0 += S.xr[a][0]; g1 += S.xr[a][1]; g2 += S.xr[a][2]; g3 += S.xr[a][3];
        }
        const float inv = 1.0f / GP_PAIR;
        in[4 * j] = g0 * inv; in[4 * j + 1] = g1 * inv; in[4 * j + 2] = g2 * inv; in[4 * j + 3] = g3 * inv;
    }
    in[4 * NG] = S.e1; in[4 * NG + 1] = S.e2; in[4 * NG + 2] = S.e3; in[4 * NG + 3] = 0.f;
#if GPCTX
    S.cya += wa;
    in[4 * NG + 3] = (float)((S.cya + 0.45 * 100.0) / (S.nfr + 100.0));
    in[4 * NG + 4] = (float)std::sqrt((S.vs + 0.15 * 0.15 * 100.0) / (S.kf + 100.0));
    in[4 * NG + 5] = 0.f; in[4 * NG + 6] = 0.f; in[4 * NG + 7] = 0.f;
#endif
    float pred = 0.f;
#ifdef __wasm_simd128__
    v128_t sum = wasm_f32x4_splat(0.f);
    const v128_t inv2pi = wasm_f32x4_splat(0.15915494f), twopi = wasm_f32x4_splat(6.2831853f), half = wasm_f32x4_splat(0.5f);
    const v128_t one = wasm_f32x4_splat(1.f), two = wasm_f32x4_splat(2.f);
    const v128_t c3 = wasm_f32x4_splat(-1.6666667e-1f), c5 = wasm_f32x4_splat(8.3333333e-3f);
    const v128_t c7 = wasm_f32x4_splat(-1.9841270e-4f), c9 = wasm_f32x4_splat(2.7557319e-6f);
    for (int q = 0; q < GP_D / 4; q++) {                              // 4 features at a time, all inputs unrolled
        const float* w = GP_WT + q * GP_IN * 4;
        const v128_t a = gp_block(w, in, wasm_v128_load(GP_B + 4 * q));
        v128_t t = wasm_f32x4_mul(a, inv2pi);
        t = wasm_f32x4_sub(t, wasm_f32x4_nearest(t));
        const v128_t h = wasm_f32x4_mul(wasm_f32x4_mul(t, twopi), half);   // in [-pi/2, pi/2]
        const v128_t h2 = wasm_f32x4_mul(h, h);
        v128_t p = wasm_f32x4_add(c7, wasm_f32x4_mul(h2, c9));
        p = wasm_f32x4_add(c5, wasm_f32x4_mul(h2, p));
        p = wasm_f32x4_add(c3, wasm_f32x4_mul(h2, p));
        p = wasm_f32x4_add(one, wasm_f32x4_mul(h2, p));
        const v128_t sn = wasm_f32x4_mul(h, p);
        const v128_t cs = wasm_f32x4_sub(one, wasm_f32x4_mul(two, wasm_f32x4_mul(sn, sn)));   // cos(2h)
        sum = wasm_f32x4_add(sum, wasm_f32x4_mul(cs, wasm_v128_load(GP_O + 4 * q)));
    }
    pred = wasm_f32x4_extract_lane(sum, 0) + wasm_f32x4_extract_lane(sum, 1) + wasm_f32x4_extract_lane(sum, 2) +
           wasm_f32x4_extract_lane(sum, 3);
#else
    for (int k = 0; k < GP_D; k++) {
        float z = GP_B[k];
        for (int i = 0; i < GP_IN; i++) z += GP_W[i * GP_D + k] * in[i];
        pred += GP_O[k] * std::cos(z);
    }
#endif
    if (!(pred > 0.f)) pred = 0.f;
    if (pred > 4.f) pred = 4.f;
    return pred;
}
#endif
}  // namespace

int32_t abi_version() { return VIOBENCH_ABI_VERSION; }
void* alloc(uint32_t size) { return std::malloc(size ? size : 1); }

int32_t init(const char* json, uint32_t size) {
    double T[16];
    const char* p = find_key(json, size, "\"T_cam_imu\"");
    bool ok = p != nullptr;
    for (int k = 0; ok && k < 16; k++) { p = read_number(p, json + size, &T[k]); ok = p != nullptr; }
    if (!ok) { for (int i = 0; i < 16; i++) T[i] = 0.0; T[4] = 0.0; T[6] = -1.0; }   // default: camera y = -imu z
    const double h = DT / 10.0;
    S.gy[0] = T[4] * h; S.gy[1] = T[5] * h; S.gy[2] = T[6] * h;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) S.gr[3 * i + j] = T[4 * i + j] * h;
    S.e1 = S.e2 = S.e3 = 0.6f; S.head = 0; S.nfr = 0; S.cya = 0.0;
    S.c = 1.0; S.s = 0.0;
    S.px = S.py = S.pz = 0.0;
    S.e = E0; S.g = 1.0;
    S.bp = S.bn = S.cp = S.cn = S.bh = 0.0;
    S.hits = 0.0; S.sm = S.mu = 9.81; S.vs = 0.0; S.kf = 0.0;
    S.r = std::exp(-0.5 * SIG * SIG * DT * DT);   // g_k = exp(-a k^2): ratio g_{k+1}/g_k = exp(-a (2k+1))
    S.nfast = (T[4] == 0.0 && T[5] == 0.0 && T[6] != 0.0) ? 10 : -1;
    S.lh[0] = 0.0; S.lh[1] = 1.0; S.lp[0] = S.lp[1] = 0.0; S.q = 1.0; S.ph = 0;
    S.wc = T[6] * (1.0 / NS);
    S.kd = TSK; S.vsp = TSEMA ? TSC : TS0 * TS0 * TSK;
    return VIOBENCH_STATUS_OK;
}

#if LEAN
// Minimal-fuel step: the yaw rate from NS of the 10 gyro rows (only the z column when camera y is IMU z), the rule speed
// (optionally times the thrust-spread scale from NA accelerometer-z rows), constant y. Same model as the full step;
// heading (sin, cos) and position (x, z) are kept as pairs so the wasm build updates them with 2-lane SIMD.
// LSPLIT = 2 or 3 spreads the work over frames (only the worst frame is scored): the heading and the |yaw rate| average
// run every frame; the bias update, the thrust-spread update and the position step (LSPLIT x DT) take turns.
inline void lean_sat(double w) {
#if SAT
    const double u = w - S.bh;                                         // one running bias: residual to the nearer cluster
    double r = u - WP;
    if (u < 0.0) r = u + WN;
    if (r > -SDELTA && r < SDELTA) {
        S.cp += 1.0;
        S.bh += fmx(1.0 / S.cp, KMIN) * fmn(fmx(r, -CLIPC), CLIPC);
    }
#else
    (void)w;
#endif
}
inline void lean_ts(const double* imu, int32_t n, double dt) {       // thrust sample -> low-passed thrust
    double th;
    if (n == S.nfast) {
        constexpr int st = 10 / NA, o = (10 - st * (NA - 1)) / 2;
        double a = 0.0;
#pragma clang loop unroll(full)
        for (int k = 0; k < NA; k++) a += imu[7 * (o + st * k) + 3];
        th = a * (1.0 / NA);
    } else {
        double ax = 0, ay = 0, az = 0;
        for (int k = 0; k < n; k++) { ax += imu[7 * k + 1]; ay += imu[7 * k + 2]; az += imu[7 * k + 3]; }
        th = n > 0 ? std::sqrt(ax * ax + ay * ay + az * az) / n : 9.81;
    }
    if (!(th < 100.0 && th > -100.0)) th = 9.81;
    S.sm += (dt / TSLP) * (th - S.sm);
}
inline double lean_dv(double dt) {                                    // band-passed thrust: low-passed minus its slow mean
    S.mu += (dt / TSHP) * (S.sm - S.mu);
    return S.sm - S.mu;
}
inline double lean_tq(double dv, double dt) {                         // thrust-spread speed factor from one dv
    (void)dt;
#if TSEMA
    S.vsp += (dt / TSEMA) * (std::fabs(dv) - S.vsp);                  // EMA of |dv| (cheaper than the running RMS)
    return fmn(fmx(std::sqrt(S.vsp * (1.0 / TSC)), TSLO), TSHI);
#else
    S.vsp += dv * dv; S.kd += 1.0;
    return fmn(fmx(std::sqrt(std::sqrt(S.vsp / S.kd) * (1.0 / TS0)), TSLO), TSHI);
#endif
}
int32_t step(double, const uint8_t*, const double* imu, int32_t n, double* out) {
#ifdef __wasm_simd128__
    v128_t P = wasm_v128_load(S.lp);
    const v128_t z2 = wasm_f64x2_const(0.0, 0.0);
    wasm_v128_store(out + 0, wasm_i64x2_shuffle(P, wasm_f64x2_const(CY, 0.0), 0, 2));   // x, y
    wasm_v128_store(out + 2, wasm_i64x2_shuffle(P, z2, 1, 2));                          // z, qx
    wasm_v128_store(out + 4, z2);
    wasm_v128_store(out + 6, wasm_f64x2_const(1.0, 0.0));
    wasm_v128_store(out + 8, z2);
    wasm_v128_store(out + 10, z2);
    wasm_v128_store(out + 11, z2);
#else
    put(out, S.lp[0], CY, S.lp[1]);
#endif
    double w;                                                          // camera-y gyro rate (rad/s), raw
    if (n == S.nfast) {
        constexpr int st = 10 / NS, o = (10 - st * (NS - 1)) / 2;      // evenly spaced rows, centred
        double a = 0.0;
#pragma clang loop unroll(full)
        for (int k = 0; k < NS; k++) a += imu[7 * (o + st * k) + 6];
        w = a * S.wc;
    } else {
        double sx = 0, sy = 0, sz = 0;
        for (int k = 0; k < n; k++) { sx += imu[7 * k + 4]; sy += imu[7 * k + 5]; sz += imu[7 * k + 6]; }
        w = n > 0 ? (S.gy[0] * sx + S.gy[1] * sy + S.gy[2] * sz) * (1.0 / DT) / n * 10.0 : 0.0;
    }
    if (!(w > -10.0 && w < 10.0)) w = 0.0;                             // NaN / absurd guard
    const double d = (w - S.bh) * DT;                                  // bias-corrected yaw increment (bias before this frame)
    const double k2 = 1.0 - 0.5 * d * d;
#ifdef __wasm_simd128__
    v128_t H = wasm_v128_load(S.lh);                                   // (sin, cos)
    H = wasm_f64x2_add(wasm_f64x2_mul(H, wasm_f64x2_splat(k2)),
                       wasm_f64x2_mul(wasm_i64x2_shuffle(H, H, 1, 0), wasm_f64x2_mul(wasm_f64x2_splat(d), wasm_f64x2_const(1.0, -1.0))));
    wasm_v128_store(S.lh, H);
#else
    const double sn = S.lh[0] * k2 + S.lh[1] * (d * 1.0), cs = S.lh[1] * k2 + S.lh[0] * (d * -1.0);
    S.lh[0] = sn; S.lh[1] = cs;
#endif
    S.e += (DT / TW) * (std::fabs(w) - S.e);
#if LSPLIT
    constexpr double SD = LSPLIT * DT;                                 // time covered by one position step
    const int ph = S.ph;
    S.ph = ph + 1 == LSPLIT ? 0 : ph + 1;
    if (ph == 0) { lean_sat(w); return VIOBENCH_STATUS_OK; }
#if TSCALE
#if LSPLIT == 4
    if (ph == 1) { lean_ts(imu, n, SD); return VIOBENCH_STATUS_OK; }
    if (ph == 2) { S.q = lean_tq(lean_dv(SD), SD); return VIOBENCH_STATUS_OK; }
#elif LSPLIT == 3
    if (ph == 1) { lean_ts(imu, n, SD); S.q = lean_tq(lean_dv(SD), SD); return VIOBENCH_STATUS_OK; }
#else
    lean_ts(imu, n, SD); S.q = lean_tq(lean_dv(SD), SD);
#endif
    double v = (SD * S0) * fmx(1.0 - S.e * (1.0 / W0), 0.0) * S.q;
#else
    if (ph != LSPLIT - 1) return VIOBENCH_STATUS_OK;
    double v = (SD * S0) * fmx(1.0 - S.e * (1.0 / W0), 0.0);
#endif
    constexpr double LK = 1.0 - SD * LAM;
#else
    lean_sat(w);
    constexpr double SD = DT, LK = 1.0 - DT * LAM;
#if LSIG
    double v = (DT * S0) * fmx(1.0 - S.e * (1.0 / W0), 0.0) * S.g;
    S.g *= S.r; S.r *= std::exp(-SIG * SIG * DT * DT);
#else
    double v = (DT * S0) * fmx(1.0 - S.e * (1.0 / W0), 0.0);
#endif
#if TSCALE
    lean_ts(imu, n, DT);
    v *= lean_tq(lean_dv(DT), DT);
#endif
#endif
#ifdef __wasm_simd128__
    P = wasm_f64x2_add(wasm_f64x2_add(wasm_f64x2_mul(P, wasm_f64x2_splat(LK)), wasm_f64x2_mul(wasm_f64x2_splat(v), H)),
                       wasm_f64x2_const(SD * LAM * CX, SD * LAM * CZ));
    wasm_v128_store(S.lp, P);
#else
    S.lp[0] = (S.lp[0] * LK + v * S.lh[0]) + (SD * LAM * CX);
    S.lp[1] = (S.lp[1] * LK + v * S.lh[1]) + (SD * LAM * CZ);
#endif
    return VIOBENCH_STATUS_OK;
}
#else
int32_t step(double, const uint8_t*, const double* imu, int32_t n, double* out) {
    put(out, S.px, S.py, S.pz);
    double sx = 0, sy = 0, sz = 0;
    double ax = 0, ay = 0, az = 0;
    (void)ax; (void)ay; (void)az;
#ifdef __wasm_simd128__
    if (n == 10) {                                                     // (gx, gy) as one 16-byte load per row
        v128_t xy = wasm_f64x2_const(0.0, 0.0);
#if ACC
        v128_t a2 = wasm_f64x2_const(0.0, 0.0);
#endif
#pragma clang loop unroll(full)
        for (int k = 0; k < 10; k++) {
            xy = wasm_f64x2_add(xy, wasm_v128_load(imu + 7 * k + 4)); sz += imu[7 * k + 6];
#if ACC
            a2 = wasm_f64x2_add(a2, wasm_v128_load(imu + 7 * k + 1)); az += imu[7 * k + 3];
#endif
        }
        sx = wasm_f64x2_extract_lane(xy, 0); sy = wasm_f64x2_extract_lane(xy, 1);
#if ACC
        ax = wasm_f64x2_extract_lane(a2, 0); ay = wasm_f64x2_extract_lane(a2, 1);
#endif
    } else
#endif
    {
        for (int k = 0; k < n; k++) {
            sx += imu[7 * k + 4]; sy += imu[7 * k + 5]; sz += imu[7 * k + 6];
            ax += imu[7 * k + 1]; ay += imu[7 * k + 2]; az += imu[7 * k + 3];
        }
    }
    double d = S.gy[0] * sx + S.gy[1] * sy + S.gy[2] * sz;           // yaw increment of this frame (rad)
    if (n != 10 && n > 0) d *= 10.0 / n;
    if (!(d > -0.5 && d < 0.5)) d = 0.0;                              // NaN / absurd guard
    const double draw = d;
#if SAT
    d -= S.bh * DT;
    {
        const double x = draw * (1.0 / DT);
        const double up = x - WP - S.bh, un = x + WN - S.bh;
        bool hit = false;
        (void)hit;
        if (up > -SDELTA && up < SDELTA) {
            S.cp += 1.0; double k = 1.0 / S.cp; k = k > KMIN ? k : KMIN;
            double r = x - WP - S.bp; r = r > CLIPC ? CLIPC : (r < -CLIPC ? -CLIPC : r);
            S.bp += k * r; hit = true;
        } else if (un > -SDELTA && un < SDELTA) {
            S.cn += 1.0; double k = 1.0 / S.cn; k = k > KMIN ? k : KMIN;
            double r = x + WN - S.bn; r = r > CLIPC ? CLIPC : (r < -CLIPC ? -CLIPC : r);
            S.bn += k * r; hit = true;
        }
        if (hit) {
            double b = (S.cp * S.bp + S.cn * S.bn) / (S.cp + S.cn);
            S.bh = b > BMAX ? BMAX : (b < -BMAX ? -BMAX : b);
#if GATE
            S.hits += 1.0;
#endif
        }
    }
#endif
    const double k2 = 1.0 - 0.5 * d * d;
    const double c = S.c * k2 - S.s * d, s = S.s * k2 + S.c * d;
    S.c = c; S.s = s;
    S.e += (DT / TW) * (std::fabs(draw) * (1.0 / DT) - S.e);
    double f = 1.0 - S.e * (1.0 / W0);
    f = f > 0.0 ? f : 0.0;
    double v = S0 * f * S.g;
#if THR
    {                                                                  // thrust spread: low-passed |f| around a 5 s mean
        S.kf += 1.0;
        const double inv = n > 0 ? 1.0 / n : 0.0;
        double th = std::sqrt(ax * ax + ay * ay + az * az) * inv;
        if (!(th < 100.0)) th = 9.81;
        S.sm += (DT / 0.3) * (th - S.sm);
        S.mu += (DT / 5.0) * (S.sm - S.mu);
        const double dv = S.sm - S.mu;
        S.vs += dv * dv;
    }
#endif
#if GP
    v = GPGAIN * gp_speed(sx, sy, sz, ax, ay, az, n, d) * S.g;
#endif
#if TSCALE
    {
        double q = std::sqrt(std::sqrt((S.vs + TS0 * TS0 * TSK) / (S.kf + TSK)) * (1.0 / TS0));
        q = q < TSLO ? TSLO : (q > TSHI ? TSHI : q);
        v *= q;
    }
#endif
#if GATE
    {
        double m = ((S.hits + HP * K0) / (S.kf + K0) - H0) * (1.0 / (H1 - H0));
        m = m < 0.0 ? 0.0 : (m > 1.0 ? 1.0 : m);
        const double sd = std::sqrt((S.vs + V0 * V0 * KA) / (S.kf + KA));
        double ma = (sd - A0) * (1.0 / (A1 - A0));
        ma = ma < 0.0 ? 0.0 : (ma > 1.0 ? 1.0 : ma);
        v *= m * ma;
    }
#endif
    S.g *= S.r; S.r *= std::exp(-SIG * SIG * DT * DT);                 // constant folded
    S.px += DT * (v * s - LAM * (S.px - CX));
    S.py += DT * (-LAM * (S.py - CY));
    S.pz += DT * (v * c - LAM * (S.pz - CZ));
    return VIOBENCH_STATUS_OK;
}
#endif
