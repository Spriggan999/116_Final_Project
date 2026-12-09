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
