// Host replay of one green-only feed (make_feeds.py) through init/step, like the sandbox but without fuel.
// usage: host_run FEED_DIR [estimates.f64]   prints "rmse <unaligned position RMSE> frames <n>"
// Linked with solution.cpp built for the host (see search.py). Learned weights / logs come from env LEARN_WFILE / LEARN_LFILE.
#include "viobench_abi.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>


// ---- enc/student side file: per-frame coarse grid of encoder (or oracle) outputs, shared by all ensemble members.
// File: $ENC_SIDE/<set>/<flight>.bin = int32 magic 'ENC1', frames, gh, gw, nch; then float16 [frames][gh][gw][nch] (NaN = no value).
// Channels: 0 ln depth (m, z-depth in that frame's camera), 1 ln sigma of ln depth, 2 flow u, 3 flow v (px, to the next frame), 4 ln flow sigma, 5 validity.
static std::vector<uint16_t> side_data; static int side_n = 0, side_gh = 0, side_gw = 0, side_nch = 0; static long side_w = 320, side_h = 240;
static std::vector<float> side_med;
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
        if ((e = std::getenv("ENC_PERT_IBIAS"))) { side_ibias = std::atof(e); side_pert = true; }   // enc/downstream: sd of a per-FRAME ln bias (whole image)
        for (char ch : path) side_seed = side_seed * 131 + (unsigned char)ch;
        if ((e = std::getenv("ENC_PERT_FBIAS"))) { uint64_t h = side_seed * 0x9E3779B97F4A7C15ull; h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 29;
            const double u1 = ((h & 0xFFFFFF) + 1.0) / 16777217.0, u2 = ((h >> 24) & 0xFFFFFF) / 16777216.0;
            side_fbias = std::atof(e) * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2); side_pert = true; }
    }
    FILE* fp = std::fopen(path.c_str(), "rb"); if (!fp) { if (std::getenv("ENC_SIDE_REQUIRED")) { std::fprintf(stderr, "no side file %s\n", path.c_str()); std::exit(3); } return; }
    int32_t hd[5]; if (std::fread(hd, 4, 5, fp) != 5 || hd[0] != 0x31434E45) { std::fprintf(stderr, "bad side file %s\n", path.c_str()); std::exit(3); }
    side_n = hd[1]; side_gh = hd[2]; side_gw = hd[3]; side_nch = hd[4];
    side_data.resize((size_t)side_n * side_gh * side_gw * side_nch);
    if (std::fread(side_data.data(), 2, side_data.size(), fp) != side_data.size()) { std::fprintf(stderr, "short side file %s\n", path.c_str()); std::exit(3); }
    std::fclose(fp);
    side_med.assign(side_n, NAN);
    for (int k = 0; k < side_n; k++) { std::vector<float> v; for (int i = 0; i < side_gh * side_gw; i++) { const float d = half2float(side_data[((size_t)k * side_gh * side_gw + i) * side_nch]); if (std::isfinite(d)) v.push_back(d); }
        if (v.size() >= 5) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); side_med[k] = v[v.size() / 2]; } }
}
extern "C" int enc_side_get(int frame, double x, double y, float* out) {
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
        out[0] += (float)(side_bias + side_fbias + ib + side_noise * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        const double s0 = std::isfinite(out[1]) ? std::exp((double)out[1]) : 0.0;
        if (side_psig > 0 || s0 > 0) out[1] = (float)std::log(std::sqrt(s0 * s0 + side_psig * side_psig));
    }
    return 1;
}
extern "C" int enc_side_median(int frame, float* out) {
    if (frame < 0 || frame >= side_n || !std::isfinite(side_med[frame])) return 0;
    out[0] = side_med[frame]; return 1;
}
// flow channels (2, 3 flow px to the next frame, 4 ln sigma px, 5 validity probability): bilinear between cell centres when all four
// neighbours exist (dense network grids), else the containing cell (sparse oracle grids).
extern "C" int enc_side_flow(int frame, double x, double y, float* out) {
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

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s FEED_DIR [estimates.f64]\n", argv[0]); return 2; }
    const char* dir = argv[1];
    std::vector<char> shape = read_file(dir, "shape.txt");
    shape.push_back(0);
    long frames, height, width, channels, imu_rows;
    if (std::sscanf(shape.data(), "%ld %ld %ld %ld %ld", &frames, &height, &width, &channels, &imu_rows) != 5) return 2;
    std::vector<char> config = read_file(dir, "config.json");
    std::vector<char> green = read_file(dir, "frames.g8");
    std::vector<char> ft = read_file(dir, "frame_times.f64"), im = read_file(dir, "imu.f64"), gtv = read_file(dir, "gt.f64");
    const double* frame_times = (const double*)ft.data();
    const double* imu = (const double*)im.data();
    const double* gt = (const double*)gtv.data();
    const size_t plane = (size_t)height * (size_t)width;
    if (green.size() != plane * (size_t)frames) { std::fprintf(stderr, "frames.g8 size mismatch\n"); return 2; }
    side_w = width; side_h = height; side_load(dir);
    if (init(config.data(), (uint32_t)config.size()) != VIOBENCH_STATUS_OK) { std::printf("rmse nan frames 0\n"); return 1; }
    std::vector<uint8_t> rgb(plane * 3, 0);
    std::vector<double> est((size_t)frames * VIOBENCH_STATE_VALUES, NAN);
    double state[VIOBENCH_STATE_VALUES], previous = -INFINITY, se = 0;
    long ws = 0, k = 0;
    for (; k < frames; k++) {
        const double t = frame_times[k];
        while (ws < imu_rows && imu[ws * VIOBENCH_IMU_ROW_VALUES] <= previous + 1e-6) ws++;
        long we = ws;
        while (we < imu_rows && imu[we * VIOBENCH_IMU_ROW_VALUES] <= t + 1e-6) we++;
        const uint8_t* g = (const uint8_t*)green.data() + (size_t)k * plane;
        for (size_t i = 0; i < plane; i++) rgb[3 * i + 1] = g[i];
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
    // a failed episode scores as if the rest were zero-filled: count missing frames as the truth's distance from origin
    for (long j = k; j < frames; j++) { const double* tr = gt + j * VIOBENCH_POSE_VALUES; se += tr[0] * tr[0] + tr[1] * tr[1] + tr[2] * tr[2]; }
    std::printf("rmse %.6f frames %ld\n", std::sqrt(se / (double)frames), k);
    return 0;
}
