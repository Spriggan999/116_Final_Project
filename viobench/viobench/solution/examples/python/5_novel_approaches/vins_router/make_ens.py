#!/usr/bin/env python3
"""make_ens.py OUT.cpp [--fuse FUSE] "FLAGS member 0" "FLAGS member 1" ...  -> one solution that runs every member and fuses them.

vins_router version of vins_hi/make_ens.py. Each member = solution.cpp compiled inside its own namespace (ENS_MEMBER) with its own
-D flags (written as #defines; the x155 pipeline flags are added to every member, a member's own flags override them). All macros
of solution.cpp (and every flag named by any member) are #undef'd between members, so members can differ in any compile-time setting.

A member spec may carry a weight class prefix "w<i>:" (default class 0); --fuse selects how the per-frame weights are formed:
  mean            plain mean (= vins_hi)
  cons:TAU        w = 1 / (1 + E_k / mean E), E_k = EMA over TAU frames of member k's squared distance to the members' mean position
  speed:V0:V1:G   class-1 members get weight G while the members' mean running RMS speed is < V0 (1 above V1, linear between);
                  class-2 members the opposite (G when fast); class 0 weight 1
  depth:Z0:Z1:G   class-1 members weight G while the members' mean adapted depth-prior centre > Z1 (1 below Z0, linear between);
                  class-2 members the opposite (G in small scenes)
Output: weighted mean position, sign-aligned normalized weighted mean quaternion, weighted mean twist.
Host builds only: if the environment variable ENS_DUMP names a file, every frame appends for every member
[x y z, rms speed, dpf centre (m), depth_avg, active tracks, resets] as float32.
"""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
X155 = ("-DPIPE=2 -DPIPE_SCHED=2 -DPIPE_DET=1 -DEDGE=1 -DEDGE_WHEN=16 -DPIPE_CAP=1.55e6 -DPIPE_MAX=4 -DCU_N2=19.13 -DCU_IMU=37180 "
        "-DCU_F0=2150 -DCU_FM=605 -DCU_CH=3.77 -DCU_SOLVE=14.23 -DCU_SOLC=11860 -DCU_DAMPC=1186 -DCU_SR=4.14 -DCU_MPK=5.87 "
        "-DCU_MPC=4140 -DCU_MFK=0.207 -DCU_MFC=1725 -DCU_DRC=13800 -DCU_TRACK=7290 -DCU_CELL=1894 -DCU_CFULL=9106 "
        "-DCU_SEARCH=141750 -DCU_PH0=0 -DCU_PHL=36470 -DCU_MID=42600")


def defs(flags):
    d = {}
    for tok in flags.split():
        m = re.fullmatch(r'-D(\w+)(?:=(.*))?', tok)
        if not m: raise SystemExit('bad flag ' + tok)
        d[m.group(1)] = m.group(2) if m.group(2) is not None else '1'
    return d


def macro_names():
    names = set()
    for f in ['solution.cpp', 'vmap.inc', 'lp_weights.h'] + [p.name for p in HERE.glob('nn_depth_weights*.h')]:
        names |= set(re.findall(r'^\s*#\s*define\s+(\w+)', (HERE / f).read_text(), re.M))
    return sorted(n for n in names if not n.startswith('__') and not n.startswith('VIOBENCH') and not n.startswith('ENS_'))


def weight_code(fuse, cls):
    """C++ that sets w[k] for alive members (sig[k][..] = member signals)."""
    if fuse == 'mean':
        return '    for (int k = 0; k < ENS_K; k++) w[k] = 1.0;'
    if fuse.startswith('cons:'):   # consistency: EMA (TAU frames) of each member's squared distance to the members' mean position
        tau = float(fuse.split(':')[1])
        return f'''    static double ce[ENS_K]; static bool ce0 = true;
    double mp[3] = {{0, 0, 0}}; int na = 0;
    for (int k = 0; k < ENS_K; k++) if (alive[k]) {{ for (int i = 0; i < 3; i++) mp[i] += o[k][i]; na++; }}
    if (na) for (int i = 0; i < 3; i++) mp[i] /= na;
    double em = 0;
    for (int k = 0; k < ENS_K; k++) {{
        if (!alive[k]) continue;
        const double e = (o[k][0] - mp[0]) * (o[k][0] - mp[0]) + (o[k][1] - mp[1]) * (o[k][1] - mp[1]) + (o[k][2] - mp[2]) * (o[k][2] - mp[2]);
        ce[k] = ce0 ? e : ce[k] + (e - ce[k]) * {1.0 / tau!r};
        em += ce[k];
    }}
    ce0 = false; em = na ? em / na + 1e-9 : 1.0;
    for (int k = 0; k < ENS_K; k++) w[k] = alive[k] ? 1.0 / (1.0 + ce[k] / em) : 0.0;'''
    kind, a0, a1, g = fuse.split(':')
    cl = '{' + ', '.join(str(c) for c in cls) + '}'
    sel = 0 if kind == 'speed' else 1
    # s in [0,1]: 1 = regime of class 1 (slow / big scene)
    if kind == 'speed':
        s = f'(m < {a0} ? 1.0 : (m > {a1} ? 0.0 : ({a1} - m) / ({a1} - {a0})))'
    elif kind == 'depth':
        s = f'(m > {a1} ? 1.0 : (m < {a0} ? 0.0 : (m - {a0}) / ({a1} - {a0})))'
    else:
        raise SystemExit('bad --fuse ' + fuse)
    return f'''    static const int cls[ENS_K] = {cl};
    double m = 0; int na = 0; for (int k = 0; k < ENS_K; k++) if (alive[k]) {{ m += sig[k][{sel}]; na++; }}
    m = na ? m / na : 0; const double s = {s};
    for (int k = 0; k < ENS_K; k++) w[k] = cls[k] == 1 ? 1.0 + ({g} - 1.0) * s : (cls[k] == 2 ? 1.0 + ({g} - 1.0) * (1.0 - s) : 1.0);'''


def main():
    args = sys.argv[1:]
    out = args.pop(0); fuse = 'mean'
    if args and args[0] == '--fuse': fuse = args[1]; args = args[2:]
    members, cls = [], []
    for fl in args:
        mm = re.match(r'w(\d+):', fl)
        cls.append(int(mm.group(1)) if mm else 0); members.append(fl[mm.end():] if mm else fl)
    extra = set(n for fl in members for n in defs(fl))
    undef = ''.join(f'#undef {n}\n' for n in sorted(set(macro_names()) | extra))
    src = ['// generated by make_ens.py: ' + str(len(members)) + ' members, fuse ' + fuse, '#include "viobench_abi.h"',
           '#include <cmath>', '#include <algorithm>', '#include <cstdint>', '#include <cstdlib>', '#include <cstring>',
           '#ifndef __wasm__', '#include <cstdio>', '#endif', '#ifdef __wasm_simd128__', '#include <wasm_simd128.h>', '#endif',
           '#define ENS_MEMBER 1']
    for k, fl in enumerate(members):
        d = defs(X155); d.update(defs(fl))
        src.append(f'// ---- member {k} (class {cls[k]}): {fl}')
        if k == 1: src.append('#define ENS_NO_MEM 1')
        src += [f'#define {n} {v}' for n, v in d.items()]
        src += [f'namespace ens{k} {{', '#include "solution.cpp"', '}', undef]
    K = len(members)
    calls_i = '\n'.join(f'    if (ens{k}::init(cfg, n) != VIOBENCH_STATUS_OK) return VIOBENCH_STATUS_ERROR;' for k in range(K))
    calls_s = '\n'.join(f'    if (alive[{k}] && ens{k}::step(t, frame, imu, nimu, o[{k}]) != VIOBENCH_STATUS_OK) alive[{k}] = false;' for k in range(K))
    sigs = '\n'.join(f'    sig[{k}][0] = std::sqrt(ens{k}::v2_avg); sig[{k}][1] = std::exp(ens{k}::dpf_lz0); sig[{k}][2] = ens{k}::depth_avg; '
                     f'{{ int c = 0; for (int i = 0; i < (int)(sizeof(ens{k}::feats) / sizeof(ens{k}::feats[0])); i++) c += ens{k}::feats[i].active; sig[{k}][3] = c; }} '
                     f'sig[{k}][4] = ens{k}::n_resets;' for k in range(K))
    src.append(f'''
#define ENS_K {K}
static bool alive[ENS_K];
#ifndef __wasm__
static FILE* ens_dump = nullptr;
#endif
extern "C" {{
VIOBENCH_EXPORT(abi_version) int32_t abi_version(void) {{ return VIOBENCH_ABI_VERSION; }}
VIOBENCH_EXPORT(alloc) void* alloc(uint32_t size) {{ return std::malloc(size); }}
VIOBENCH_EXPORT(init) int32_t init(const char* cfg, uint32_t n) {{
    for (int k = 0; k < ENS_K; k++) alive[k] = true;
#ifndef __wasm__
    if (const char* p = std::getenv("ENS_DUMP")) ens_dump = std::fopen(p, "wb");
#endif
{calls_i}
    return VIOBENCH_STATUS_OK;
}}
VIOBENCH_EXPORT(step) int32_t step(double t, const uint8_t* frame, const double* imu, int32_t nimu, double* out) {{
    static double o[ENS_K][VIOBENCH_STATE_VALUES];
    static double sig[ENS_K][5];
    double w[ENS_K];
{calls_s}
{sigs}
    for (int k = 0; k < ENS_K; k++) {{
        if (!alive[k]) continue;
        bool ok = true; for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) ok = ok && std::isfinite(o[k][i]);
        if (!ok) alive[k] = false;
    }}
#ifndef __wasm__
    if (ens_dump) for (int k = 0; k < ENS_K; k++) {{
        float r[8] = {{(float)o[k][0], (float)o[k][1], (float)o[k][2], (float)sig[k][0], (float)sig[k][1], (float)sig[k][2], (float)sig[k][3], (float)sig[k][4]}};
        if (!alive[k]) for (int i = 0; i < 3; i++) r[i] = NAN;
        std::fwrite(r, sizeof(float), 8, ens_dump);
    }}
    if (ens_dump) std::fflush(ens_dump);
#endif
{weight_code(fuse, cls)}
    double s[VIOBENCH_STATE_VALUES] = {{0}}; double ws = 0; int r = -1;
    for (int k = 0; k < ENS_K; k++) {{
        if (!alive[k] || !(w[k] > 0)) continue;
        if (r < 0) r = k;
        const double sg = (o[k][3] * o[r][3] + o[k][4] * o[r][4] + o[k][5] * o[r][5] + o[k][6] * o[r][6]) < 0 ? -1.0 : 1.0;
        for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) s[i] += w[k] * (i >= 3 && i < 7 ? sg : 1.0) * o[k][i];
        ws += w[k];
    }}
    if (!(ws > 0)) {{ for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) out[i] = 0; out[6] = 1; return VIOBENCH_STATUS_OK; }}
    for (int i = 0; i < VIOBENCH_STATE_VALUES; i++) out[i] = s[i] / ws;
    double qn = std::sqrt(out[3] * out[3] + out[4] * out[4] + out[5] * out[5] + out[6] * out[6]);
    if (!(qn > 1e-12)) {{ out[3] = out[4] = out[5] = 0; out[6] = 1; }} else for (int i = 3; i < 7; i++) out[i] /= qn;
    return VIOBENCH_STATUS_OK;
}}
}}
''')
    Path(out).write_text('\n'.join(src))


if __name__ == '__main__':
    main()
