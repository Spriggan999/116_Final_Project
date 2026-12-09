// host_run_p: host_run.cpp (learned/tools) + controlled real-world perturbations from the environment (host only).
// usage: host_run_p FEED_DIR [estimates.f64]   prints "rmse <unaligned position RMSE> frames <n>"
// Long feeds: FEED_DIR/chain.txt lists part directories whose frames.g8 are concatenated (gt/imu/times come from FEED_DIR).
// Perturbations (all default off):
//   VR_TD=s        IMU time stamps += s (camera-IMU offset; > 0: IMU stamps late, i.e. image stamps early)
//   VR_ROT=x,y,z   deg, rotation vector applied to the given R_cam_imu (R' = Exp(r) R): extrinsic calibration error
//   VR_FS=k        fx, fy given to the solution x k (intrinsic error); VR_CX=px, VR_CY=px principal-point error
//   VR_K1=k        residual radial distortion in the image: pixel at normalized u_d shows the scene at u_d (1 - k r_d^2)
//   VR_RS=s        rolling-shutter readout time (row y exposed at t + (y/H - 0.5) s; rotation-only warp from the gyro)
//   VR_GAIN=sd     auto-exposure: log gain AR(1) per frame (innovation sd, pole 0.98) + VR_GSTEP prob. of a +-0.3 step
//   VR_AN, VR_GN   extra IMU white noise (m/s^2, rad/s) per sample; VR_VIB=a, VR_VIBF=Hz: accel vibration (random axis)
//   VR_TJ=s        frame time stamp jitter sd (stamp != capture time)
//   VR_DUP=p       probability per frame that the image is a repeat of the last delivered one (dropped frame filled)
//   VR_SKIP=n      start at frame n (mid-flight start; GT re-expressed relative to frame n, RMSE over frames n..)
//   VR_SEED=n
#include "viobench_abi.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cstdint>
// ---- enc/student side file: per-frame coarse grid of encoder (or oracle) outputs, shared by all ensemble members.
// File: $ENC_SIDE/<set>/<flight>.bin = int32 magic 'ENC1', frames, gh, gw, nch; then float16 [frames][gh][gw][nch] (NaN = no value).
// Channels: 0 ln depth (m, z-depth in that frame's camera), 1 ln sigma of ln depth, 2 flow u, 3 flow v (px, to the next frame), 4 ln flow sigma, 5 validity.
static std::vector<uint16_t> side_data; static int side_n = 0, side_gh = 0, side_gw = 0, side_nch = 0; static long side_w = 320, side_h = 240;
static std::vector<float> side_med; static long side_off = 0; static double side_drift = 0; static std::vector<float> side_dr;
static double side_ibias = 0, side_pflow = 0; static bool side_pert = false; static double side_bias = 0, side_fbias = 0, side_noise = 0, side_psig = 0; static uint64_t side_seed = 0;
static float half2float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; uint32_t f;
    if (e == 0) { if (m == 0) f = s << 31; else { int ee = -1; uint32_t mm = m; do { ee++; mm <<= 1; } while (!(mm & 1024)); f = (s << 31) | ((uint32_t)(127 - 15 - ee) << 23) | ((mm & 1023) << 13); } }
    else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
static void side_load(const char* feed) {
    const char* root = std::getenv("ENC_SIDE"); if (!root) return;
    std::string f(feed); while (!f.empty() && f.back() == '/') f.pop_back();
    const size_t a = f.rfind('/'); const size_t b = a == std::string::npos ? std::string::npos : f.rfind('/', a - 1);
    const std::string path = std::string(root) + "/" + f.substr(b == std::string::npos ? 0 : b + 1) + ".bin";
    {   const char* e;
        if ((e = std::getenv("ENC_PERT_BIAS"))) { side_bias = std::atof(e); side_pert = true; }
        if ((e = std::getenv("ENC_PERT_NOISE"))) { side_noise = std::atof(e); side_pert = true; }
        if ((e = std::getenv("ENC_PERT_SIG"))) { side_psig = std::atof(e); side_pert = true; }
        if ((e = std::getenv("ENC_PERT_FLOW"))) side_pflow = std::atof(e);   // enc/downstream: sd (px) of noise on the side-file flow (chaos replicates)
        if ((e = std::getenv("ENC_PERT_DRIFT"))) { side_drift = std::atof(e); side_pert = true; }   // oracle2: smooth in-flight ln-scale drift (sd), ENC_PERT_DRIFT_T frames
        if ((e = std::getenv("ENC_PERT_IBIAS"))) { side_ibias = std::atof(e); side_pert = true; }   // enc/downstream: sd of a per-FRAME ln bias (whole image)
        for (char ch : path) side_seed = side_seed * 131 + (unsigned char)ch;
        if ((e = std::getenv("ENC_PERT_FBIAS"))) { uint64_t h = side_seed * 0x9E3779B97F4A7C15ull; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
            const double u1 = ((h & 0xFFFFFF) + 1.0) / 16777217.0, u2 = ((h >> 24) & 0xFFFFFF) / 16777216.0;
            side_fbias = std::atof(e) * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2); side_pert = true;  if (std::getenv("OR_DBG")) std::fprintf(stderr, "FBIAS %.4f\n", side_fbias); }
    }
    FILE* fp = std::fopen(path.c_str(), "rb"); if (!fp) { if (std::getenv("ENC_SIDE_REQUIRED")) { std::fprintf(stderr, "no side file %s\n", path.c_str()); std::exit(3); } return; }
    int32_t hd[5]; if (std::fread(hd, 4, 5, fp) != 5 || hd[0] != 0x31434E45) { std::fprintf(stderr, "bad side file %s\n", path.c_str()); std::exit(3); }
    side_n = hd[1]; side_gh = hd[2]; side_gw = hd[3]; side_nch = hd[4];
    side_data.resize((size_t)side_n * side_gh * side_gw * side_nch);
    if (std::fread(side_data.data(), 2, side_data.size(), fp) != side_data.size()) { std::fprintf(stderr, "short side file %s\n", path.c_str()); std::exit(3); }
    std::fclose(fp);
    if (side_drift > 0) {   // oracle2: 8 sinusoids, periods log-uniform in [T/2, 4T], random phases; unit sd (amplitude sqrt(2/8))
        const double T = std::getenv("ENC_PERT_DRIFT_T") ? std::atof(std::getenv("ENC_PERT_DRIFT_T")) : 200.0; uint64_t h = side_seed ^ 0x1234567ull;
        auto un = [&]() { h ^= h >> 12; h ^= h << 25; h ^= h >> 27; return ((h * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0); };
        double per[8], ph[8]; for (int i = 0; i < 8; i++) { per[i] = 0.5 * T * std::exp(un() * std::log(8.0)); ph[i] = 6.283185307179586 * un(); }
        side_dr.assign(side_n, 0.0f);
        for (int k = 0; k < side_n; k++) { double v = 0; for (int i = 0; i < 8; i++) v += 0.5 * std::sin(6.283185307179586 * k / per[i] + ph[i]); side_dr[k] = (float)v; }
    }
    side_med.assign(side_n, NAN);
    for (int k = 0; k < side_n; k++) { std::vector<float> v; for (int i = 0; i < side_gh * side_gw; i++) { const float d = half2float(side_data[((size_t)k * side_gh * side_gw + i) * side_nch]); if (std::isfinite(d)) v.push_back(d); }
        if (v.size() >= 5) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); side_med[k] = v[v.size() / 2]; } }
}
extern "C" int enc_side_get(int frame, double x, double y, float* out) {
    frame += (int)side_off;
    if (frame < 0 || frame >= side_n) return 0;
    int gx = (int)(x * side_gw / side_w), gy = (int)(y * side_gh / side_h);
    if (gx < 0 || gy < 0 || gx >= side_gw || gy >= side_gh) return 0;
    const uint16_t* p = &side_data[(((size_t)frame * side_gh + gy) * side_gw + gx) * side_nch];
    for (int c = 0; c < side_nch && c < 8; c++) out[c] = half2float(p[c]);
    for (int c = side_nch; c < 8; c++) out[c] = NAN;
    if (!std::isfinite(out[0])) return 0;
    if (side_pert) {   // accuracy-requirement experiments: ENC_PERT_BIAS (ln), ENC_PERT_FBIAS (sd of a per-flight ln bias), ENC_PERT_NOISE (sd per lookup), ENC_PERT_SIG (reported sigma, combined with the file's)
        uint64_t h = ((uint64_t)frame * 1000003u + (uint64_t)gy * 1009u + (uint64_t)gx) * 0x9E3779B97F4A7C15ull + side_seed; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
        const double u1 = ((h & 0xFFFFFF) + 1.0) / 16777217.0, u2 = ((h >> 24) & 0xFFFFFF) / 16777216.0;
        double ib = 0;
        if (side_ibias > 0) { uint64_t g = ((uint64_t)frame * 2654435761u + 77) * 0x9E3779B97F4A7C15ull + side_seed; g ^= g >> 29; g *= 0xBF58476D1CE4E5B9ull; g ^= g >> 32;
            const double v1 = ((g & 0xFFFFFF) + 1.0) / 16777217.0, v2 = ((g >> 24) & 0xFFFFFF) / 16777216.0; ib = side_ibias * std::sqrt(-2.0 * std::log(v1)) * std::cos(6.283185307179586 * v2); }
        if (side_drift > 0) ib += side_drift * side_dr[frame];
        out[0] += (float)(side_bias + side_fbias + ib + side_noise * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        const double s0 = std::isfinite(out[1]) ? std::exp((double)out[1]) : 0.0;
        if (side_psig > 0 || s0 > 0) out[1] = (float)std::log(std::sqrt(s0 * s0 + side_psig * side_psig));
    }
    return 1;
}
extern "C" int enc_side_median(int frame, float* out) {
    frame += (int)side_off;
    if (frame < 0 || frame >= side_n || !std::isfinite(side_med[frame])) return 0;
    out[0] = side_med[frame]; return 1;
}
// flow channels (2, 3 flow px to the next frame, 4 ln sigma px, 5 validity probability): bilinear between cell centres when all four
// neighbours exist (dense network grids), else the containing cell (sparse oracle grids).
extern "C" int enc_side_flow(int frame, double x, double y, float* out) {
    frame += (int)side_off;
    if (frame < 0 || frame >= side_n || side_nch < 4) return 0;
    const double gxf = x * side_gw / side_w - 0.5, gyf = y * side_gh / side_h - 0.5;
    int x0 = (int)std::floor(gxf), y0 = (int)std::floor(gyf); double ax = gxf - x0, ay = gyf - y0;
    if (x0 < 0) { x0 = 0; ax = 0; } if (y0 < 0) { y0 = 0; ay = 0; }
    if (x0 >= side_gw - 1) { x0 = side_gw - 2; ax = 1; } if (y0 >= side_gh - 1) { y0 = side_gh - 2; ay = 1; }
    auto at = [&](int gy, int gx, int c) { return c < side_nch ? half2float(side_data[(((size_t)frame * side_gh + gy) * side_gw + gx) * side_nch + c]) : NAN; };
    const double w[4] = {(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay}; const int oy[4] = {0, 0, 1, 1}, ox[4] = {0, 1, 0, 1};
    bool all = true; for (int i = 0; i < 4; i++) all = all && std::isfinite(at(y0 + oy[i], x0 + ox[i], 2)) && std::isfinite(at(y0 + oy[i], x0 + ox[i], 3));
    float v[4];   // channels 2..5
    if (all) { for (int c = 0; c < 4; c++) { double a = 0; for (int i = 0; i < 4; i++) a += w[i] * at(y0 + oy[i], x0 + ox[i], 2 + c); v[c] = (float)a; } }
    else {
        int gx = (int)(x * side_gw / side_w), gy = (int)(y * side_gh / side_h);
        if (gx < 0 || gy < 0 || gx >= side_gw || gy >= side_gh) return 0;
        for (int c = 0; c < 4; c++) v[c] = at(gy, gx, 2 + c);
        if (!std::isfinite(v[2]) && !(std::isfinite(v[0]) && std::isfinite(v[1]))) return 0;
    }
    if (side_pflow > 0) { uint64_t h = ((uint64_t)frame * 1000003u + (uint64_t)(x * 64) * 1009u + (uint64_t)(y * 64)) * 0x9E3779B97F4A7C15ull + side_seed; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
        const double u1 = ((h & 0xFFFFFF) + 1.0) / 16777217.0, u2 = ((h >> 24) & 0xFFFFFF) / 16777216.0, r = side_pflow * std::sqrt(-2.0 * std::log(u1));
        v[0] += (float)(r * std::cos(6.283185307179586 * u2)); v[1] += (float)(r * std::sin(6.283185307179586 * u2)); }
    out[0] = v[0]; out[1] = v[1]; out[2] = std::isfinite(v[2]) ? std::exp(v[2]) : NAN; out[3] = std::isfinite(v[3]) ? v[3] : 1.0f;
    return 1;
}


static std::vector<char> read_file(const char* dir, const char* name) {
    char path[4096];
    std::snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> data((size_t)n + 1, 0);
    if (std::fread(data.data(), 1, (size_t)n, f) != (size_t)n) { std::fprintf(stderr, "short read %s\n", path); std::exit(2); }
    std::fclose(f);
    data.resize((size_t)n);
    return data;
}
extern "C" { int or_have = 0; double or_g[3] = {0, 0, -9.81}, or_v0[3] = {0, 0, 0}; }   // oracle2: GT gravity / start velocity (start-IMU world)
static bool parse3(const std::vector<char>& js, const char* key, double* v) {   // "key": [a, b, c]
    std::string t(js.begin(), js.end()); const size_t p = t.find(key); if (p == std::string::npos) return false;
    const char* c = t.c_str() + p + std::strlen(key); for (int i = 0; i < 3; i++) { while (*c && !((*c >= '0' && *c <= '9') || *c == '-' || *c == '.')) c++; char* e; v[i] = std::strtod(c, &e); c = e; }
    return true;
}
static double envd(const char* k, double d) { const char* e = std::getenv(k); return e ? std::atof(e) : d; }
static uint64_t rs_ = 88172645463325252ULL;
static double urand() { rs_ ^= rs_ >> 12; rs_ ^= rs_ << 25; rs_ ^= rs_ >> 27; return ((rs_ * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0) + 1e-12; }
static double gauss() { const double a = urand(), b = urand(); return std::sqrt(-2 * std::log(a)) * std::cos(6.283185307179586 * b); }
static double num_after(const char* s, size_t n, const char* key, double def) {
    const size_t kl = std::strlen(key);
    for (size_t i = 0; i + kl < n; i++) if (std::memcmp(s + i, key, kl) == 0) {
        const char* p = s + i + kl; while (p < s + n && !((*p >= '0' && *p <= '9') || *p == '-' || *p == '.')) p++; return std::strtod(p, nullptr); }
    return def;
}
static void expso3(const double* w, double* R) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    double a = th > 1e-12 ? std::sin(th) / th : 1.0, b = th > 1e-12 ? (1 - std::cos(th)) / (th * th) : 0.5;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        double k2 = 0; for (int l = 0; l < 3; l++) k2 += K[3 * i + l] * K[3 * l + j];
        R[3 * i + j] = (i == j) + a * K[3 * i + j] + b * k2;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s FEED_DIR [estimates.f64]\n", argv[0]); return 2; }
    const char* dir = argv[1];
    std::vector<char> shape = read_file(dir, "shape.txt");
    shape.push_back(0);
    long frames, height, width, channels, imu_rows;
    if (std::sscanf(shape.data(), "%ld %ld %ld %ld %ld", &frames, &height, &width, &channels, &imu_rows) != 5) return 2;
    std::vector<char> config = read_file(dir, "config.json");
    std::vector<char> green;
    {
        char path[4096]; std::snprintf(path, sizeof path, "%s/chain.txt", dir);
        FILE* f = std::fopen(path, "r");
        if (f) {
            char line[4096];
            while (std::fgets(line, sizeof line, f)) {
                line[std::strcspn(line, "\r\n")] = 0; if (!line[0]) continue;
                std::vector<char> g = read_file(line, "frames.g8"); green.insert(green.end(), g.begin(), g.end());
            }
            std::fclose(f);
        } else green = read_file(dir, "frames.g8");
    }
    std::vector<char> ft = read_file(dir, "frame_times.f64"), im = read_file(dir, "imu.f64"), gtv = read_file(dir, "gt.f64");
    double* frame_times = (double*)ft.data();
    double* imu = (double*)im.data();
    double* gt = (double*)gtv.data();
    const long skip = (long)envd("VR_SKIP", 0);
    // ---- oracle2: GT IMU side data (OR_IMU=dir with <set>__<flight>.json/.imu from an/imuside.py) ----
    //   OR_BIAS=1: subtract the fitted constant biases from the IMU; OR_CLEAN=1: replace the IMU by the noise-free bias-free rows;
    //   always (when the json exists): or_g / or_v0 = gravity and GT velocity at the start frame in the start-IMU world.
    if (const char* od = std::getenv("OR_IMU")) {
        std::string f(dir); while (!f.empty() && f.back() == '/') f.pop_back();
        const size_t a = f.rfind('/'); const size_t b = f.rfind('/', a - 1);
        const std::string key = std::string(od) + "/" + f.substr(b + 1, a - b - 1) + "__" + f.substr(a + 1);
        FILE* jf = std::fopen((key + ".json").c_str(), "rb");
        if (!jf) { std::fprintf(stderr, "no OR_IMU json %s\n", key.c_str()); std::exit(3); }
        std::fclose(jf);
        std::vector<char> js = read_file(od, (key.substr(std::strlen(od) + 1) + ".json").c_str());
        double bg[3], ba[3], g0[3]; parse3(js, "\"bg\":", bg); parse3(js, "\"ba\":", ba); parse3(js, "\"g\":", g0);
        double Tq[16] = {0, -1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 1};
        {   const char* k = "\"T_cam_imu\""; const size_t kl = std::strlen(k); const size_t n = config.size(); const char* c = config.data();
            for (size_t i = 0; i + kl < n; i++) if (std::memcmp(c + i, k, kl) == 0) { const char* p = c + i + kl; const char* end = c + n; int got = 0;
                while (p < end && got < 16) { if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') { char* e; double v = std::strtod(p, &e); if (e == p) { p++; continue; } Tq[got++] = v; p = e; } else p++; }
                break; } }
        double Rc[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rc[3 * i + j] = Tq[4 * i + j];
        const long s0 = (skip > 0 && skip < frames) ? skip : 0;
        auto q2m = [](const double* q, double* R) { const double x = q[0], y = q[1], z = q[2], w = q[3];
            const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
            std::memcpy(R, M, sizeof M); };
        double Rcs[9], Ris[9], T1[9]; q2m(gt + 7 * s0 + 3, Rcs);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double z = 0; for (int l = 0; l < 3; l++) z += Rcs[3 * i + l] * Rc[3 * l + j]; T1[3 * i + j] = z; }   // R_c0_cs Rci
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double z = 0; for (int l = 0; l < 3; l++) z += Rc[3 * l + i] * T1[3 * l + j]; Ris[3 * i + j] = z; }   // R_i0_is = Rci^T R_c0_cs Rci
        const long ka = s0 > 0 ? s0 - 1 : s0, kb = s0 + 1 < frames ? s0 + 1 : s0;
        double vc[3], vi[3]; for (int i = 0; i < 3; i++) vc[i] = (gt[7 * kb + i] - gt[7 * ka + i]) / (frame_times[kb] - frame_times[ka]);
        for (int i = 0; i < 3; i++) vi[i] = Rc[i] * vc[0] + Rc[3 + i] * vc[1] + Rc[6 + i] * vc[2];   // Rci^T v_c0
        for (int i = 0; i < 3; i++) { or_g[i] = Ris[i] * g0[0] + Ris[3 + i] * g0[1] + Ris[6 + i] * g0[2]; or_v0[i] = Ris[i] * vi[0] + Ris[3 + i] * vi[1] + Ris[6 + i] * vi[2]; }
        or_have = 1;
        if (envd("OR_BIAS", 0) > 0) for (long i = 0; i < imu_rows; i++) for (int a2 = 0; a2 < 3; a2++) { imu[7 * i + 1 + a2] -= ba[a2]; imu[7 * i + 4 + a2] -= bg[a2]; }
        if (envd("OR_CLEAN", 0) > 0) { std::vector<char> ci = read_file(od, (key.substr(std::strlen(od) + 1) + ".imu").c_str());
            if (ci.size() != (size_t)imu_rows * 7 * 8) { std::fprintf(stderr, "bad clean imu\n"); std::exit(3); } std::memcpy(imu, ci.data(), ci.size()); }
        if (std::getenv("OR_DBG")) std::fprintf(stderr, "OR g %.4f %.4f %.4f v0 %.3f %.3f %.3f bg %.4f %.4f %.4f ba %.4f %.4f %.4f\n", or_g[0], or_g[1], or_g[2], or_v0[0], or_v0[1], or_v0[2], bg[0], bg[1], bg[2], ba[0], ba[1], ba[2]);
    }
    if (skip > 0 && skip < frames) {   // gt_k <- inv(G_skip) G_k (pose rows [x y z qx qy qz qw])
        auto q2m = [](const double* q, double* R) { const double x = q[0], y = q[1], z = q[2], w = q[3];
            const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
            std::memcpy(R, M, sizeof M); };
        double R0[9], p0[3]; q2m(gt + 7 * skip + 3, R0); for (int i = 0; i < 3; i++) p0[i] = gt[7 * skip + i];
        for (long k = skip; k < frames; k++) {
            double* g = gt + 7 * k; double R[9]; q2m(g + 3, R); double d[3] = {g[0] - p0[0], g[1] - p0[1], g[2] - p0[2]}, Rn[9];
            for (int i = 0; i < 3; i++) g[i] = R0[i] * d[0] + R0[3 + i] * d[1] + R0[6 + i] * d[2];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rn[3 * i + j] = R0[i] * R[j] + R0[3 + i] * R[3 + j] + R0[6 + i] * R[6 + j];
            const double tr = Rn[0] + Rn[4] + Rn[8]; double q[4];
            if (tr > 0) { const double S = std::sqrt(tr + 1) * 2; q[3] = 0.25 * S; q[0] = (Rn[7] - Rn[5]) / S; q[1] = (Rn[2] - Rn[6]) / S; q[2] = (Rn[3] - Rn[1]) / S; }
            else if (Rn[0] > Rn[4] && Rn[0] > Rn[8]) { const double S = std::sqrt(1 + Rn[0] - Rn[4] - Rn[8]) * 2; q[3] = (Rn[7] - Rn[5]) / S; q[0] = 0.25 * S; q[1] = (Rn[1] + Rn[3]) / S; q[2] = (Rn[2] + Rn[6]) / S; }
            else if (Rn[4] > Rn[8]) { const double S = std::sqrt(1 + Rn[4] - Rn[0] - Rn[8]) * 2; q[3] = (Rn[2] - Rn[6]) / S; q[0] = (Rn[1] + Rn[3]) / S; q[1] = 0.25 * S; q[2] = (Rn[5] + Rn[7]) / S; }
            else { const double S = std::sqrt(1 + Rn[8] - Rn[0] - Rn[4]) * 2; q[3] = (Rn[3] - Rn[1]) / S; q[0] = (Rn[2] + Rn[6]) / S; q[1] = (Rn[5] + Rn[7]) / S; q[2] = 0.25 * S; }
            for (int i = 0; i < 4; i++) g[3 + i] = q[i];
        }
    }
    const size_t plane = (size_t)height * (size_t)width;
    side_w = width; side_h = height; side_off = (skip > 0 && skip < frames) ? skip : 0; side_load(dir);
    if (green.size() != plane * (size_t)frames) { std::fprintf(stderr, "frames.g8 size mismatch\n"); return 2; }

    rs_ ^= (uint64_t)(envd("VR_SEED", 1) * 7919) + std::hash<std::string>()(std::string(dir));
    // ---- config perturbation (intrinsics / extrinsics) ----
    const double fx = num_after(config.data(), config.size(), "\"fx\"", 120), fy = num_after(config.data(), config.size(), "\"fy\"", 120);
    const double cx = num_after(config.data(), config.size(), "\"cx\"", 159.5), cy = num_after(config.data(), config.size(), "\"cy\"", 119.5);
    double T[16] = {0, -1, 0, 0, 0, 0, -1, 0, 1, 0, 0, 0, 0, 0, 0, 1};
    {
        const char* k = "\"T_cam_imu\""; const size_t kl = std::strlen(k); const size_t n = config.size(); const char* c = config.data();
        for (size_t i = 0; i + kl < n; i++) if (std::memcmp(c + i, k, kl) == 0) {
            const char* p = c + i + kl; const char* end = c + n; int got = 0;
            while (p < end && got < 16) {
                if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') { char* e; double v = std::strtod(p, &e); if (e == p) { p++; continue; } T[got++] = v; p = e; }
                else p++;
            }
            break;
        }
    }
    double Rci[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rci[3 * i + j] = T[4 * i + j];   // true R_cam_imu
    const char* er = std::getenv("VR_ROT");
    const double fs = envd("VR_FS", 1.0), dcx = envd("VR_CX", 0), dcy = envd("VR_CY", 0);
    if (er || fs != 1.0 || dcx != 0 || dcy != 0) {
        double T2[16]; std::memcpy(T2, T, sizeof T);
        if (er) {
            double r[3] = {0, 0, 0}; std::sscanf(er, "%lf,%lf,%lf", &r[0], &r[1], &r[2]);
            for (double& v : r) v *= M_PI / 180;
            double D[9]; expso3(r, D);
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s = 0; for (int l = 0; l < 3; l++) s += D[3 * i + l] * Rci[3 * l + j]; T2[4 * i + j] = s; }
        }
        char buf[2048];
        int w = std::snprintf(buf, sizeof buf, "{\"width\": %ld, \"height\": %ld, \"fx\": %.10g, \"fy\": %.10g, \"cx\": %.10g, \"cy\": %.10g, \"T_cam_imu\": [", width, height, fx * fs, fy * fs, cx + dcx, cy + dcy);
        for (int i = 0; i < 4; i++) w += std::snprintf(buf + w, sizeof buf - w, "%s[%.12g, %.12g, %.12g, %.12g]", i ? ", " : "", T2[4 * i], T2[4 * i + 1], T2[4 * i + 2], T2[4 * i + 3]);
        w += std::snprintf(buf + w, sizeof buf - w, "]}");
        config.assign(buf, buf + w);
    }
    // ---- IMU perturbation ----
    const double td = envd("VR_TD", 0), an = envd("VR_AN", 0), gn = envd("VR_GN", 0), vib = envd("VR_VIB", 0), vibf = envd("VR_VIBF", 93);
    std::vector<double> imu_true(imu, imu + 7 * imu_rows);   // unperturbed copy (rolling-shutter warp uses the true gyro)
    {
        double ax[3] = {gauss(), gauss(), gauss()}; const double na = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
        double ph = 6.283 * urand();
        for (long i = 0; i < imu_rows; i++) {
            double* r = imu + 7 * i;
            const double s = vib != 0 ? vib * std::sin(6.283185307179586 * vibf * r[0] + ph) : 0;
            ph += 0.05 * gauss();
            for (int a = 0; a < 3; a++) { r[1 + a] += an * gauss() + s * ax[a] / na; r[4 + a] += gn * gauss(); }
            r[0] += td;
        }
    }
    // ---- frame time jitter ----
    const double tj = envd("VR_TJ", 0);
    std::vector<double> ft_true(frame_times, frame_times + frames);
    if (tj > 0) for (long k = 0; k < frames; k++) { frame_times[k] += tj * gauss(); if (k > 0 && frame_times[k] <= frame_times[k - 1] + 0.005) frame_times[k] = frame_times[k - 1] + 0.005; }
    // ---- image perturbation set-up ----
    const double k1 = envd("VR_K1", 0), rsr = envd("VR_RS", 0), gsd = envd("VR_GAIN", 0), gstep = envd("VR_GSTEP", 0);
    const bool warp = k1 != 0 || rsr != 0;
    std::vector<float> mapx, mapy;
    if (k1 != 0) {
        mapx.resize(plane); mapy.resize(plane);
        for (long y = 0; y < height; y++) for (long x = 0; x < width; x++) {
            const double u = (x - cx) / fx, v = (y - cy) / fy, r2 = u * u + v * v, s = 1 - k1 * r2;
            mapx[y * width + x] = (float)(cx + fx * u * s); mapy[y * width + x] = (float)(cy + fy * v * s);
        }
    }
    double lg = 0;   // log gain
    long gi = 0;     // gyro index for the rolling-shutter warp

    if (init(config.data(), (uint32_t)config.size()) != VIOBENCH_STATUS_OK) { std::printf("rmse nan frames 0\n"); return 1; }
    std::vector<uint8_t> rgb(plane * 3, 0);
    std::vector<uint8_t> gimg(plane);
    std::vector<double> est((size_t)frames * VIOBENCH_STATE_VALUES, NAN);
    double state[VIOBENCH_STATE_VALUES], previous = -INFINITY, se = 0;
    long ws = 0, k = skip > 0 && skip < frames ? skip : 0;
    if (k > 0) previous = frame_times[k - 1];
    const long k_first = k;
    const double dup = envd("VR_DUP", 0); long dsrc = k;
    for (; k < frames; k++) {
        const double t = frame_times[k];
        while (ws < imu_rows && imu[ws * VIOBENCH_IMU_ROW_VALUES] <= previous + 1e-6) ws++;
        long we = ws;
        while (we < imu_rows && imu[we * VIOBENCH_IMU_ROW_VALUES] <= t + 1e-6) we++;
        if (!(dup > 0 && k > k_first && urand() < dup)) dsrc = k;   // VR_DUP: a dropped frame is filled with the last delivered image
        const uint8_t* g = (const uint8_t*)green.data() + (size_t)dsrc * plane;
        if (warp) {
            double wc[3] = {0, 0, 0};   // true angular rate in the camera frame at the true capture time
            if (rsr != 0) {
                const double tc = ft_true[k];
                while (gi + 1 < imu_rows && imu_true[7 * (gi + 1)] <= tc) gi++;
                double wi[3] = {0, 0, 0}; int nn = 0;
                for (long j = gi - 2; j <= gi + 2; j++) if (j >= 0 && j < imu_rows) { for (int a = 0; a < 3; a++) wi[a] += imu_true[7 * j + 4 + a]; nn++; }
                for (int a = 0; a < 3; a++) wi[a] /= nn > 0 ? nn : 1;
                for (int i = 0; i < 3; i++) wc[i] = Rci[3 * i] * wi[0] + Rci[3 * i + 1] * wi[1] + Rci[3 * i + 2] * wi[2];
            }
            for (long y = 0; y < height; y++) {
                double D[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                if (rsr != 0) { const double dt = (y / (double)height - 0.5) * rsr; double r[3] = {wc[0] * dt, wc[1] * dt, wc[2] * dt}; expso3(r, D); }
                for (long x = 0; x < width; x++) {
                    double sx = x, sy = y;
                    if (k1 != 0) { sx = mapx[y * width + x]; sy = mapy[y * width + x]; }
                    if (rsr != 0) {   // ray of this row's camera expressed in the mid-exposure camera: D r
                        const double u = (sx - cx) / fx, v = (sy - cy) / fy;
                        const double X = D[0] * u + D[1] * v + D[2], Y = D[3] * u + D[4] * v + D[5], Z = D[6] * u + D[7] * v + D[8];
                        sx = cx + fx * X / Z; sy = cy + fy * Y / Z;
                    }
                    if (sx < 0) sx = 0; if (sy < 0) sy = 0; if (sx > width - 1.001) sx = width - 1.001; if (sy > height - 1.001) sy = height - 1.001;
                    const long x0 = (long)sx, y0 = (long)sy; const double ax = sx - x0, ay = sy - y0;
                    const uint8_t* q = g + y0 * width + x0;
                    const double vv = (1 - ay) * ((1 - ax) * q[0] + ax * q[1]) + ay * ((1 - ax) * q[width] + ax * q[width + 1]);
                    gimg[y * width + x] = (uint8_t)(vv + 0.5);
                }
            }
            g = gimg.data();
        }
        if (gsd > 0 || gstep > 0) {
            lg = 0.98 * lg + gsd * gauss();
            if (gstep > 0 && urand() < gstep) lg += urand() < 0.5 ? -0.3 : 0.3;
            if (lg > 0.7) lg = 0.7; if (lg < -0.7) lg = -0.7;
            const double gg = std::exp(lg);
            for (size_t i = 0; i < plane; i++) { double v = g[i] * gg; rgb[3 * i + 1] = (uint8_t)(v > 255 ? 255 : v + 0.5); }
        } else for (size_t i = 0; i < plane; i++) rgb[3 * i + 1] = g[i];
        for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) state[i] = NAN;
        if (step(t, rgb.data(), imu + ws * VIOBENCH_IMU_ROW_VALUES, (int32_t)(we - ws), state) != VIOBENCH_STATUS_OK) break;
        bool ok = true;
        for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) ok = ok && std::isfinite(state[i]);
        if (!ok) break;
        std::memcpy(&est[(size_t)k * VIOBENCH_STATE_VALUES], state, sizeof state);
        const double* tr = gt + k * VIOBENCH_POSE_VALUES;
        const double dx = state[0] - tr[0], dy = state[1] - tr[1], dz = state[2] - tr[2];
        se += dx * dx + dy * dy + dz * dz;
        previous = t;
        ws = we;
    }
    if (argc > 2) { FILE* f = std::fopen(argv[2], "wb"); if (f) { std::fwrite(est.data(), sizeof(double), est.size(), f); std::fclose(f); } }
    for (long j = k; j < frames; j++) { const double* tr = gt + j * VIOBENCH_POSE_VALUES; se += tr[0] * tr[0] + tr[1] * tr[1] + tr[2] * tr[2]; }
    std::printf("rmse %.6f frames %ld\n", std::sqrt(se / (double)(frames - k_first)), k);
    return 0;
}
