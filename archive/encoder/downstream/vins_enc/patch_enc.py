"""patch_enc.py: solution.orig.cpp (= vins_real/solution.cpp, unmodified) -> solution.cpp with the ENC_* hooks (default off)."""
from pathlib import Path
s = Path('solution.orig.cpp').read_text()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)

# 1. flags
rep('''#ifndef DPF_SIG
#define DPF_SIG 1.0''', '''#ifndef ENC_DPF
#define ENC_DPF 0                // enc/student host experiments: 1 = per-feature depth prior from a side file (encoder output or oracle;
#endif                           //   enc_side_get, host_run_enc.cpp), 2 = only the global prior centre follows the file's frame median.
#ifndef ENC_SIG                  //   A feature without a side value keeps the estimator's own prior (bit-identical to ENC_DPF 0).
#define ENC_SIG 0.3              // sigma (ln depth) of a side-file prior; <= 0: the file's sigma channel x ENC_SIGK, clamped to [ENC_SMIN, ENC_SMAX]
#endif
#ifndef ENC_SIGK
#define ENC_SIGK 1.0
#endif
#ifndef ENC_SMIN
#define ENC_SMIN 0.05
#endif
#ifndef ENC_SMAX
#define ENC_SMAX 2.0
#endif
#ifndef ENC_OFF
#define ENC_OFF 0.0              // added to the side file's ln depth
#endif
#ifndef ENC_LAT
#define ENC_LAT 0                // frames of latency: the side value of frame k can be used from frame k + ENC_LAT on
#endif
#ifndef ENC_REL
#define ENC_REL 0                // 1 (with ENC_DPF 1): prior centre = estimator's own adaptive centre + ENC_RELK x (file ln depth - file frame median)
#endif
#ifndef ENC_RELK
#define ENC_RELK 1.0
#endif
#ifndef ENC_GK
#define ENC_GK 0.2               // ENC_DPF 2: gain of the global centre towards the frame median
#endif
#if ENC_DPF && !defined(__wasm__)
extern "C" int enc_side_get(int frame, double x, double y, float* out);       // 1: out[0] = ln depth, out[1] = ln sigma (may be NaN), ...
extern "C" int enc_side_median(int frame, float* out);                        // 1: out[0] = median ln depth of the frame
#endif
#ifndef DPF_SIG
#define DPF_SIG 1.0''')
# 2. WF fields
rep('''#if NN_DEPTH || FLOOR_DPF
    double dmu, dsig;   // learned depth prior: ln-depth centre (anchor camera) and sigma
#define DPF_LZ(F) ((F).dmu)
#define DPF_S(F) ((F).dsig)
#else''', '''#if NN_DEPTH || FLOOR_DPF
    double dmu, dsig;   // learned depth prior: ln-depth centre (anchor camera) and sigma
#define DPF_LZ(F) ((F).dmu)
#define DPF_S(F) ((F).dsig)
#elif ENC_DPF == 1
    double dmu, dsig; bool own; int enc_try;   // side-file depth prior (own: set), last anchor frame tried
#define DPF_LZ(F) ((F).own ? (F).dmu : dpf_lz0)
#define DPF_S(F) ((F).own ? (F).dsig : (DPF_SIG_GROW > 0 ? dpf_sig_eff() : DPFSIG_))
#else''')
# 3. per-member dlog path
rep('''const char* p = std::getenv("VINS_DLOG"); if (p) dlog = std::fopen(p, "w"); }''', '''const char* p = std::getenv("VINS_DLOG");
#ifdef ENS_ID
        if (p) { char pb[4096]; std::snprintf(pb, sizeof pb, "%s.%d", p, ENS_ID); dlog = std::fopen(pb, "w"); }
#else
        if (p) dlog = std::fopen(p, "w");
#endif
    }''')
# 4. lookup helpers (before wf_alloc) + wf_alloc
rep('''static int wf_alloc(int live) {''', '''#if ENC_DPF == 1
static long enc_n_set = 0, enc_n_try = 0;
static void enc_dpf_try(WF& F) {   // side-file prior at the anchor observation (frame F.ser[0]) once it is available
    if (F.own || F.nobs < 1 || F.enc_try == F.ser[0] || frame_no < F.ser[0] + ENC_LAT) return;
#if EDGE
    if (F.edge) return;
#endif
    F.enc_try = F.ser[0]; enc_n_try++;
    float o[8];
#ifndef __wasm__
    if (!enc_side_get(F.ser[0], F.u[0] * fx + cx, F.v[0] * fy + cy, o)) return;
#else
    return;
#endif
#if ENC_REL
    float md[2]; if (!enc_side_median(F.ser[0], md)) return;        // relative use: only the depth RATIO to the frame median comes from the file,
    double mu = dpf_lz0 + ENC_RELK * ((double)o[0] - (double)md[0]) + ENC_OFF, sg = ENC_SIG;   // the scale stays the estimator's own (adaptive centre)
#else
    double mu = (double)o[0] + ENC_OFF, sg = ENC_SIG;
#endif
    if (!(ENC_SIG > 0)) { sg = std::isfinite(o[1]) ? ENC_SIGK * std::exp((double)o[1]) : DPFSIG_; if (sg < ENC_SMIN) sg = ENC_SMIN; if (sg > ENC_SMAX) sg = ENC_SMAX; }
    const double lo = std::log(MIN_DEPTH), hi = std::log(MAX_DEPTH); if (mu < lo) mu = lo; if (mu > hi) mu = hi;
    F.dmu = mu; F.dsig = sg; F.own = true; enc_n_set++;
}
static void enc_dpf_refresh() { for (int w = 0; w < MAX_WF; w++) if (wf[w].used && !wf[w].own) enc_dpf_try(wf[w]); }
#elif ENC_DPF == 2
static void enc_dpf_refresh() {
#ifndef __wasm__
    float o[2]; const int k = frame_no - 1 - ENC_LAT;
    if (k >= 0 && enc_side_median(k, o)) { dpf_lz0 += ENC_GK * ((double)o[0] + ENC_OFF - dpf_lz0); const double lo = std::log(DPF_ADAPT_LO), hi = std::log(DPF_ADAPT_HI); if (dpf_lz0 < lo) dpf_lz0 = lo; if (dpf_lz0 > hi) dpf_lz0 = hi; }
#endif
}
#endif
static int wf_alloc(int live) {''')
rep('''#elif FLOOR_DPF
        if (live >= 0) floor_depth_set(F, feats[live]); else { F.dmu = dpf_lz0; F.dsig = DPFSIG_; }
#endif
        return w; }''', '''#elif FLOOR_DPF
        if (live >= 0) floor_depth_set(F, feats[live]); else { F.dmu = dpf_lz0; F.dsig = DPFSIG_; }
#elif ENC_DPF == 1
        F.own = false; F.enc_try = -1; F.dmu = 0; F.dsig = 1;
#endif
        return w; }''')
# 5. first observation: immediate lookup (ENC_LAT 0)
rep('''    F.enu[F.nobs] = f.enx; F.env[F.nobs] = f.eny;
#endif
    F.nobs++;
''', '''    F.enu[F.nobs] = f.enx; F.env[F.nobs] = f.eny;
#endif
    F.nobs++;
#if ENC_DPF == 1
    enc_dpf_try(F);
#endif
''')
# 6. reanchor
rep('''#if NN_DEPTH || FLOOR_DPF
    if (q[2] > MIN_DEPTH && q[2] < MAX_DEPTH) F.dmu += std::log(q[2] * F.lam);   // the prior follows the point to the new anchor
#endif''', '''#if NN_DEPTH || FLOOR_DPF
    if (q[2] > MIN_DEPTH && q[2] < MAX_DEPTH) F.dmu += std::log(q[2] * F.lam);   // the prior follows the point to the new anchor
#elif ENC_DPF == 1
    if (F.own && q[2] > MIN_DEPTH && q[2] < MAX_DEPTH) F.dmu += std::log(q[2] * F.lam);
#endif''')
# 7. once per frame, before the frame's work
rep('''    step_sched(imu, nimu, out);''', '''#if ENC_DPF
    enc_dpf_refresh();
#endif
    step_sched(imu, nimu, out);''')
rep('''    step_pipe(imu, nimu, out);''', '''#if ENC_DPF
    enc_dpf_refresh();
#endif
    step_pipe(imu, nimu, out);''')
# ---------------------------------------------------------------- uses (b) and (c): flow sigma / validity / LK start
# 8. flags + host hooks
rep("""#ifndef ENC_DPF
#define ENC_DPF 0 """, """#ifndef ENC_LK
#define ENC_LK 0                 // 1: LK starts at previous position + side-file flow; 2: second LK start there when the first fails or
#endif                           //    ends more than ENC_LK_PX away; the better fit is kept
#ifndef ENC_LK_PX
#define ENC_LK_PX 1.0
#endif
#ifndef ENC_VAL
#define ENC_VAL 0.0              // >0: a track is dropped when the side-file validity (probability) at its position is below this
#endif
#ifndef ENC_OBS
#define ENC_OBS 0.0              // >0: observation sigma^2 = SIG_PX^2 + (ENC_OBS * side-file flow sigma)^2
#endif
#ifndef ENC_OBS_MAX
#define ENC_OBS_MAX 8.0          // cap (px) of the side-file flow sigma
#endif
#define ENC_FLOW_ON (ENC_LK || (ENC_VAL > 0) || (ENC_OBS > 0))
#ifndef __wasm__
extern "C" int enc_side_flow(int frame, double x, double y, float* out);      // 1: out = flow u, v (px, frame -> frame + 1), sigma (px), validity
#include <cstdio>
#include <cstdlib>
static FILE* enc_tlog = nullptr; static bool enc_tlog_init = false;
#endif
#ifndef ENC_DPF
#define ENC_DPF 0 """)
# 9. tracker
rep("""            if (!inside(x, y, 4 * PR + 4)) { x = px; y = py; }
#if EDGE
            PM2(f.edge ? 41 : 40);""", """            float eo[4] = {0, 0, 0, 1}; bool he = false; float ex = 0, ey = 0;
#ifndef __wasm__
            if (ENC_FLOW_ON) { he = enc_side_flow(frame_no - 1, f.x, f.y, eo) != 0; ex = f.x + eo[0]; ey = f.y + eo[1]; }
#endif
            const bool hl = he && std::isfinite(ex) && std::isfinite(ey) && inside(ex, ey, 4 * PR + 4);
            if (ENC_LK == 1 && hl) { x = ex; y = ey; }
            if (!inside(x, y, 4 * PR + 4)) { x = px; y = py; }
            const float xs0 = x, ys0 = y; (void)xs0; (void)ys0;
#if EDGE
            PM2(f.edge ? 41 : 40);""")
rep("""            ok = r >= 0 && r <= MAX_RES + NA_DMR; f.lkr = r;
        }""", """            if (ENC_LK == 2 && hl && (r < 0 || r > MAX_RES + NA_DMR || std::fabs(x - ex) + std::fabs(y - ey) > ENC_LK_PX)) {
                float x2 = ex, y2 = ey, off2 = 0;
#if EDGE
                const float r2 = f.edge ? LK_EDGE_FN(f, x2, y2, off2, LK_FINE) : ((LK_FAST && PR == 3) ? lk_fast(f, x2, y2, off2, LK_FINE) : lk(f, x2, y2, off2, LK_FINE));
#else
                const float r2 = (LK_FAST && PR == 3) ? lk_fast(f, x2, y2, off2, LK_FINE) : lk(f, x2, y2, off2, LK_FINE);
#endif
                if (r2 >= 0 && (r < 0 || r2 < r)) { x = x2; y = y2; off = off2; r = r2; }
            }
            ok = r >= 0 && r <= MAX_RES + NA_DMR; f.lkr = r;
            if (ENC_VAL > 0 && ok && he && eo[3] < ENC_VAL) ok = false;
            if (ENC_OBS > 0) f.lkr = he && std::isfinite(eo[2]) ? (eo[2] < ENC_OBS_MAX ? eo[2] : (float)ENC_OBS_MAX) : 0.0f;
#ifndef __wasm__
            if (!enc_tlog_init) { enc_tlog_init = true; const char* p = std::getenv("ENC_TLOG");
#ifdef ENS_ID
                if (p && ENS_ID < 2) { char pb[4096]; std::snprintf(pb, sizeof pb, "%s.%d", p, ENS_ID); enc_tlog = std::fopen(pb, "w"); }   // members 0 and 1 only (size)
#else
                if (p) enc_tlog = std::fopen(p, "w");
#endif
            }
            if (enc_tlog && f.wf >= 0) std::fprintf(enc_tlog, "%ld %d %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.3f %d\\n", (long)wf[f.wf].uid, frame_no, f.x, f.y, x, y, xs0, ys0, px, py, r, ok ? 1 : 0);
#endif
        }""")
# 10. observation weights (window solve + the two per-feature depth loops)
rep("""        const double sq = LK_R0 > 0 ? SIGPX_ * std::sqrt(1.0 + (F.q[q0] / LK_R0) * (F.q[q0] / LK_R0)) : SIGPX_;   // weaker for a poor LK fit""",
    """        const double sq = ENC_OBS > 0 ? std::sqrt(SIGPX_ * SIGPX_ + (ENC_OBS * F.q[q0]) * (ENC_OBS * F.q[q0])) : (LK_R0 > 0 ? SIGPX_ * std::sqrt(1.0 + (F.q[q0] / LK_R0) * (F.q[q0] / LK_R0)) : SIGPX_);   // weaker for a poor LK fit""")
rep("""            const double en = std::sqrt(e0 * e0 + e1 * e1), wh = en / SIGPX_ <= HUBER ? 1.0 : HUBER * SIGPX_ / en;""",
    """            const double en = std::sqrt(e0 * e0 + e1 * e1), sqo = ENC_OBS > 0 ? std::sqrt(SIGPX_ * SIGPX_ + (ENC_OBS * F.q[o]) * (ENC_OBS * F.q[o])) : SIGPX_;
            const double wh = ENC_OBS > 0 ? (en / sqo <= HUBER ? 1.0 : HUBER * sqo / en) * (SIGPX_ * SIGPX_ / (sqo * sqo)) : (en / SIGPX_ <= HUBER ? 1.0 : HUBER * SIGPX_ / en);""", 2)

# ---------------------------------------------------------------- enc/downstream: online scale state for the side-file depth prior (ENC_SCALE)
# ln z_true = s + ln z_net. s: scalar random-walk Kalman state per ensemble member, measured at marginalisation from features that carry a
# side-file prior AND have a large triangulation angle (their own depth is fixed by parallax, so the IMU-metric window sets s).
# The prior then uses centre dnet + s and sigma sqrt(dsig^2 + P_s): while s is unknown the prior is weak.
rep("""#ifndef ENC_SIGK
#define ENC_SIGK 1.0""", """#ifndef ENC_SCALE
#define ENC_SCALE 0              // 1: online scale state s (see enc/downstream PROGRESS)
#endif
#ifndef ENC_S0
#define ENC_S0 0.0               // initial s (ln)
#endif
#ifndef ENC_SP0
#define ENC_SP0 0.7              // initial sd of s (ln)
#endif
#ifndef ENC_SQ
#define ENC_SQ 0.003             // random walk of s per frame (ln; 0.003 -> 0.13 per 100 s)
#endif
#ifndef ENC_SR
#define ENC_SR 0.4               // sd of one feature's measurement of s (net per-feature error + triangulation)
#endif
#ifndef ENC_SPAR
#define ENC_SPAR 0.1             // rad: triangulation angle for a feature to measure s
#endif
#ifndef ENC_SGATE
#define ENC_SGATE 3.0            // reject a measurement whose innovation exceeds this many sd
#endif
static double enc_s = ENC_S0, enc_P = ENC_SP0 * ENC_SP0; static long enc_s_n = 0;
#ifndef ENC_SIGK
#define ENC_SIGK 1.0""")
rep("""    double dmu, dsig; bool own; int enc_try;   // side-file depth prior (own: set), last anchor frame tried
#define DPF_LZ(F) ((F).own ? (F).dmu : dpf_lz0)
#define DPF_S(F) ((F).own ? (F).dsig : (DPF_SIG_GROW > 0 ? dpf_sig_eff() : DPFSIG_))""",
"""    double dmu, dsig, dnet; bool own; int enc_try;   // side-file depth prior (own: set), raw net ln depth at the anchor, last anchor frame tried
#if ENC_SCALE
#define DPF_LZ(F) ((F).own ? (F).dnet + enc_s : dpf_lz0)
#define DPF_S(F) ((F).own ? std::sqrt((F).dsig * (F).dsig + enc_P) : (DPF_SIG_GROW > 0 ? dpf_sig_eff() : DPFSIG_))
#else
#define DPF_LZ(F) ((F).own ? (F).dmu : dpf_lz0)
#define DPF_S(F) ((F).own ? (F).dsig : (DPF_SIG_GROW > 0 ? dpf_sig_eff() : DPFSIG_))
#endif""")
rep("""    F.dmu = mu; F.dsig = sg; F.own = true; enc_n_set++;""", """    F.dnet = (double)o[0] + ENC_OFF;
    F.dmu = mu; F.dsig = sg; F.own = true; enc_n_set++;""")
rep("""    if (F.own && q[2] > MIN_DEPTH && q[2] < MAX_DEPTH) F.dmu += std::log(q[2] * F.lam);""",
    """    if (F.own && q[2] > MIN_DEPTH && q[2] < MAX_DEPTH) { F.dmu += std::log(q[2] * F.lam); F.dnet += std::log(q[2] * F.lam); }""")
rep("""static void enc_dpf_refresh() { for (int w = 0; w < MAX_WF; w++) if (wf[w].used && !wf[w].own) enc_dpf_try(wf[w]); }""",
    """static void enc_dpf_refresh() { if (ENC_SCALE) enc_P += ENC_SQ * ENC_SQ;
#ifndef __wasm__
    if (ENC_SCALE && frame_no % 100 == 0 && std::getenv("ENC_SDBG")) std::fprintf(stderr, "SDBG %d s %.3f sd %.3f n %ld set %ld try %ld lz0 %.3f\\n", frame_no, enc_s, std::sqrt(enc_P), enc_s_n, enc_n_set, enc_n_try, dpf_lz0);
#endif
    for (int w = 0; w < MAX_WF; w++) if (wf[w].used && !wf[w].own) enc_dpf_try(wf[w]); }""")
rep("""        if (DPF_ADAPT > 0 && fb_on[w] && F.nobs >= 2) {   // room depth scale from features with a large triangulation angle""",
"""#if ENC_DPF == 1 && ENC_SCALE
        if (fb_on[w] && F.own && F.lam_ok && F.nobs >= 2 && F.lam > 0) {   // scale state measurement from a well-triangulated feature
            double pwv[3]; const int kl = fidx(F.ser[F.nobs - 1]);
            if (kl >= 0 && wf_point(F, pwv)) {
                M3 Ra, Rl; double ca[3], cl[3]; cam_pose(fidx(F.ser[0]), Ra, ca); cam_pose(kl, Rl, cl);
                double a[3], b[3]; for (int i = 0; i < 3; i++) { a[i] = pwv[i] - ca[i]; b[i] = pwv[i] - cl[i]; }
                const double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
                const double cs = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
                if (cs < std::cos(ENC_SPAR)) {
                    const double e = (-std::log(F.lam) - F.dnet) - enc_s, S = enc_P + ENC_SR * ENC_SR;
                    if (std::isfinite(e) && e * e < ENC_SGATE * ENC_SGATE * S) { const double K = enc_P / S; enc_s += K * e; enc_P *= (1 - K); enc_s_n++; }
                }
            }
        }
#endif
        if (DPF_ADAPT > 0 && fb_on[w] && F.nobs >= 2) {   // room depth scale from features with a large triangulation angle""")

# ENC_LK 3 (enc/downstream oracle): the side-file flow position REPLACES the LK result whenever available (perfect tracking of that step,
# the track survives LK failures while the side file has a value)
rep("""            ok = r >= 0 && r <= MAX_RES + NA_DMR; f.lkr = r;
            if (ENC_VAL > 0""", """            if (ENC_LK == 3 && hl) { x = ex; y = ey; r = 0; }
            ok = r >= 0 && r <= MAX_RES + NA_DMR; f.lkr = r;
            if (ENC_VAL > 0""")

Path('solution.cpp').write_text(s)
print('patched')
