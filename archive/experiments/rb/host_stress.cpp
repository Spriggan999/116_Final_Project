// Stress replay: like learned/tools/host_run.cpp plus env options
//   RB_SKIP=s     start s seconds into the flight (moving, possibly tilted start); GT rebased to the new first camera
//   RB_TS=2       2x time compression (every 2nd frame / IMU row, gyro x2, thrust re-derived)
//   RB_BLANK=a,b  frames with output time in [a,b) replaced by flat gray (vision outage)
//   RB_CROP=1     central 160x120 crop upsampled 2x (FoV roughly halved), fx,fy doubled
//   RB_GB=x       add x rad/s gyro bias on all axes ; RB_AB=x add x m/s^2 to thrust
// prints "rmse <unaligned RMSE> frames <n> maxerr <m>"
#include "viobench_abi.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static std::vector<char> read_file(const char* dir, const char* name) {
    char path[4096]; std::snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = std::fopen(path, "rb"); if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<char> d((size_t)n); if (std::fread(d.data(), 1, (size_t)n, f) != (size_t)n) std::exit(2); std::fclose(f); return d;
}
static double envd(const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; }
struct Q { double x, y, z, w; };
static void qmat(const double* q, double R[9]) {  // x y z w
    double x = q[0], y = q[1], z = q[2], w = q[3];
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - z * w); R[2] = 2 * (x * z + y * w);
    R[3] = 2 * (x * y + z * w); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - x * w);
    R[6] = 2 * (x * z - y * w); R[7] = 2 * (y * z + x * w); R[8] = 1 - 2 * (x * x + y * y);
}
static void mm(const double A[9], const double B[9], double C[9]) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s = 0; for (int k = 0; k < 3; k++) s += A[i * 3 + k] * B[k * 3 + j]; C[i * 3 + j] = s; } }
static void tr(const double A[9], double B[9]) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) B[j * 3 + i] = A[i * 3 + j]; }
int main(int argc, char** argv) {
    const char* dir = argv[1];
    std::vector<char> shape = read_file(dir, "shape.txt"); shape.push_back(0);
    long frames, height, width, channels, imu_rows;
    std::sscanf(shape.data(), "%ld %ld %ld %ld %ld", &frames, &height, &width, &channels, &imu_rows);
    std::vector<char> config = read_file(dir, "config.json"); config.push_back(0);
    std::vector<char> green = read_file(dir, "frames.g8");
    std::vector<char> ftv = read_file(dir, "frame_times.f64"), imv = read_file(dir, "imu.f64"), gtv = read_file(dir, "gt.f64");
    const double* ft0 = (const double*)ftv.data(); const double* im0 = (const double*)imv.data(); const double* gt0 = (const double*)gtv.data();
    const double SKIP = envd("RB_SKIP", 0), GB = envd("RB_GB", 0), AB = envd("RB_AB", 0);
    const int TS = (int)envd("RB_TS", 1), CROP = (int)envd("RB_CROP", 0);
    double b0 = -1, b1 = -1; if (const char* b = std::getenv("RB_BLANK")) std::sscanf(b, "%lf,%lf", &b0, &b1);
    // config: parse T_cam_imu rotation and fx.. ; rewrite fx/fy when cropping
    std::string cfg(config.data());
    double fx = 0, fy = 0, cx = 159.5, cy = 119.5;
    auto num = [&](const char* key) { size_t p = cfg.find(key); return p == std::string::npos ? 0.0 : std::atof(cfg.c_str() + cfg.find(':', p) + 1); };
    fx = num("\"fx\""); fy = num("\"fy\""); cx = num("\"cx\""); cy = num("\"cy\"");
    double Tci[9];
    { size_t p = cfg.find("T_cam_imu"); const char* s = cfg.c_str() + p; int k = 0; double v[16];
      while (k < 16 && *s) { if ((*s >= '0' && *s <= '9') || *s == '-' ) { char* e; v[k++] = std::strtod(s, &e); s = e; } else s++; }
      for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Tci[i * 3 + j] = v[i * 4 + j]; }
    double Tfull[16]; { size_t p = cfg.find("T_cam_imu"); const char* s = cfg.c_str() + p; int k = 0;
      while (k < 16 && *s) { if ((*s >= '0' && *s <= '9') || *s == '-' ) { char* e; Tfull[k++] = std::strtod(s, &e); s = e; } else s++; } }
    double Ric[9]; tr(Tci, Ric);
    // RB_FLIP: 1 = FRD (z down), 2 = x up (EuRoC-like), 3 = mount tilted RB_TILT deg about y
    const int FLIP = (int)envd("RB_FLIP", 0);
    double F[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (FLIP == 1) { double G[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1}; std::memcpy(F, G, sizeof F); }
    if (FLIP == 2) { double G[9] = {0, 0, 1, 0, 1, 0, -1, 0, 0}; std::memcpy(F, G, sizeof F); }   // old z -> new x
    if (FLIP == 3) { const double a = envd("RB_TILT", 20) * M_PI / 180; double G[9] = {std::cos(a), 0, std::sin(a), 0, 1, 0, -std::sin(a), 0, std::cos(a)}; std::memcpy(F, G, sizeof F); }
    if (FLIP) {   // T' = T * diag(F^T, 1)
        double Ft[9]; tr(F, Ft); double Rn[9]; mm(Tci, Ft, Rn);
        char buf[700];
        std::snprintf(buf, sizeof buf, "{\"width\": 320, \"height\": 240, \"fx\": %.10g, \"fy\": %.10g, \"cx\": %.10g, \"cy\": %.10g, \"T_cam_imu\": [[%.12g, %.12g, %.12g, %.12g], [%.12g, %.12g, %.12g, %.12g], [%.12g, %.12g, %.12g, %.12g], [0.0, 0.0, 0.0, 1.0]]}",
                      fx, fy, cx, cy, Rn[0], Rn[1], Rn[2], Tfull[3], Rn[3], Rn[4], Rn[5], Tfull[7], Rn[6], Rn[7], Rn[8], Tfull[11]);
        cfg = buf;
    }
    if (CROP) {
        char buf[512];
        std::snprintf(buf, sizeof buf, "{\"width\": 320, \"height\": 240, \"fx\": %.10g, \"fy\": %.10g, \"cx\": 159.5, \"cy\": 119.5, \"T_cam_imu\": %s",
                      2 * fx, 2 * fy, cfg.substr(cfg.find('[', cfg.find("T_cam_imu"))).c_str());
        cfg = buf;
    }
    // frame selection
    long k0 = 0; while (k0 < frames && ft0[k0] - ft0[0] < SKIP - 1e-9) k0++;
    std::vector<long> fsel; for (long k = k0; k < frames; k += TS) fsel.push_back(k);
    const double tbase = SKIP > 0 ? ft0[k0] - ft0[0] : 0.0;   // new time = (old time - tbase) / TS (first frame stays at ~0.045)
    // imu rows: keep those after the previous kept frame window
    std::vector<double> imu; long nimu = 0;
    // smoothed thrust for TS
    std::vector<double> fzs(imu_rows, 0);
    for (long i = 0; i < imu_rows; i++) { double s = 0; int n = 0; for (long j = i - 8; j < i + 8; j++) if (j >= 0 && j < imu_rows) { s += im0[j * 7 + 3]; n++; } fzs[i] = s / n; }
    double Rc0[9];   // c0 of the original flight -> world (level start assumed): R_w_c = R_ic * R_c0_ck
    for (long i = 0; i < imu_rows; i++) {
        const double* r = im0 + i * 7;
        if (r[0] < tbase - 1e-9 || (i % TS) != 0) continue;
        double row[7]; for (int c = 0; c < 7; c++) row[c] = r[c];
        row[0] = (r[0] - tbase) / TS;
        for (int c = 4; c < 7; c++) row[c] = r[c] * TS + GB;
        if (TS != 1) {
            long kf = (long)std::floor((r[0] - ft0[0]) / (ft0[1] - ft0[0]) + 0.5); if (kf < 0) kf = 0; if (kf >= frames) kf = frames - 1;
            double Rcc[9], Rwc[9], Rwb[9]; qmat(gt0 + kf * 7 + 3, Rcc); mm(Ric, Rcc, Rwc); mm(Rwc, Tci, Rwb);
            // (R^T g)_z with g = (0,0,-9.81): -9.81 * Rwb[2][2]
            const double gz = -9.81 * Rwb[8];
            row[3] = TS * TS * fzs[i] + (TS * TS - 1) * gz + (r[3] - fzs[i]);
        }
        row[3] += AB;
        if (FLIP) { double av[3] = {row[1], row[2], row[3]}, wv[3] = {row[4], row[5], row[6]};
            for (int q = 0; q < 3; q++) { row[1 + q] = F[q * 3] * av[0] + F[q * 3 + 1] * av[1] + F[q * 3 + 2] * av[2]; row[4 + q] = F[q * 3] * wv[0] + F[q * 3 + 1] * wv[1] + F[q * 3 + 2] * wv[2]; } }
        imu.insert(imu.end(), row, row + 7); nimu++;
    }
    // GT rebase: T_new0_k = T_c0_new0^-1 T_c0_k
    double Rn0[9], pn0[3]; qmat(gt0 + k0 * 7 + 3, Rn0); for (int i = 0; i < 3; i++) pn0[i] = gt0[k0 * 7 + i];
    std::string cs = cfg; std::vector<char> cfgb(cs.begin(), cs.end());
    if (init(cfgb.data(), (uint32_t)cfgb.size()) != VIOBENCH_STATUS_OK) { std::printf("rmse nan frames 0\n"); return 1; }
    const size_t plane = (size_t)height * width;
    std::vector<uint8_t> rgb(plane * 3, 0);
    double state[VIOBENCH_STATE_VALUES], previous = -INFINITY, se = 0, maxe = 0;
    long ws = 0, n = 0, nf = (long)fsel.size();
    FILE* fo = argc > 2 ? std::fopen(argv[2], "wb") : nullptr;
    for (; n < nf; n++) {
        const long k = fsel[n];
        const double t = (ft0[k] - tbase) / TS;
        while (ws < nimu && imu[ws * 7] <= previous + 1e-6) ws++;
        long we = ws; while (we < nimu && imu[we * 7] <= t + 1e-6) we++;
        const uint8_t* g = (const uint8_t*)green.data() + (size_t)k * plane;
        const bool blank = t >= b0 && t < b1;
        if (blank) for (size_t i = 0; i < plane; i++) rgb[3 * i + 1] = 110;
        else if (CROP) { for (long y = 0; y < height; y++) for (long x = 0; x < width; x++) rgb[3 * (y * width + x) + 1] = g[(60 + y / 2) * width + 80 + x / 2]; }
        else for (size_t i = 0; i < plane; i++) rgb[3 * i + 1] = g[i];
        for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) state[i] = NAN;
        if (step(t, rgb.data(), imu.data() + ws * 7, (int32_t)(we - ws), state) != VIOBENCH_STATUS_OK) break;
        bool ok = true; for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) ok = ok && std::isfinite(state[i]);
        if (!ok) break;
        const double* p = gt0 + k * 7; double d[3] = {p[0] - pn0[0], p[1] - pn0[1], p[2] - pn0[2]}, tp[3];
        for (int i = 0; i < 3; i++) tp[i] = Rn0[0 * 3 + i] * d[0] + Rn0[1 * 3 + i] * d[1] + Rn0[2 * 3 + i] * d[2];
        const double ex = state[0] - tp[0], ey = state[1] - tp[1], ez = state[2] - tp[2];
        const double e2 = ex * ex + ey * ey + ez * ez; se += e2; if (e2 > maxe) maxe = e2;
        if (fo) { double rowo[9] = {t, state[0], state[1], state[2], std::sqrt(e2), std::sqrt(tp[0]*tp[0]+tp[1]*tp[1]+tp[2]*tp[2]), tp[0], tp[1], tp[2]}; std::fwrite(rowo, 8, 9, fo); }
        previous = t; ws = we;
    }
    if (fo) std::fclose(fo);
    for (long j = n; j < nf; j++) { const long k = fsel[j]; const double* p = gt0 + k * 7; double d[3] = {p[0] - pn0[0], p[1] - pn0[1], p[2] - pn0[2]}; se += d[0]*d[0]+d[1]*d[1]+d[2]*d[2]; }
    std::printf("rmse %.6f frames %ld maxerr %.3f\n", std::sqrt(se / (double)nf), n * 1200 / (nf ? nf : 1), std::sqrt(maxe));
    return 0;
}
