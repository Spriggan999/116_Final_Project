"""report.py [--wandb] : FUEL.md + LADDER.md from build/fuel_v2.json and build/net_*.json; optionally logs both tables to W&B
(project vio-encoder, group student, run student-fuel-v1)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; B = ROOT / 'build'
REF_WORST = 6.3e6; RULE = 0.042

fuel = json.loads((B / 'fuel_v2.json').read_text())
def kind(r):
    n = r['name']
    if n.startswith('stem'): return 'stem conv over 2 frames (int16 pair-dot)', 'int16 in, 7-bit out'
    if n.startswith('conv'):
        k = n.split('_')[0]; f = n.split('_')[1]
        d = {'A16': ('form A in-vec dot', 'int16'), 'B16': ('form B pair dot', 'int16'), 'A8': ('form A relaxed dot', 'int8 relaxed'), 'B8': ('form B relaxed quad dot', 'int8 relaxed'),
             'B8p': ('form B pair dot, plain-SIMD fallback', 'int8 weights, plain SIMD'), 'Bf': ('form B splat mul+add', 'f32')}[f]
        return f"{k} {d[0]}" + (' (weights loaded from memory)' if 'memw' in n else ''), d[1]
    if n.startswith('dw'): return 'depthwise 3x3', {'16': 'int16 (Q15)', '8': 'int8', 'f': 'f32'}[r['prec']]
    return n.rsplit('_', 2)[0] if r['op'] not in ('read', 'mix') else n, {'2': 'int16', '1': 'bytes', '': ''}.get(r['prec'], r['prec'])
rows = []
for r in fuel['rows']:
    op, prec = kind(r); rows.append([r['name'], op, prec, r['macs_row'], r['fuel_row'], r['fuel_per_mac'], r['fuel_per_out'], r['fixed']])

nets = {}
for p in sorted(B.glob('net_*.json')):
    d = json.loads(p.read_text()); nets[(d['name'], d['plain'])] = d

L = []
L.append("# Fuel per multiply-add of the student inference kernel (measured in the official viobench sandbox)\n")
L.append("Method: `fuel/gen_bench.py` generates one case per op and shape with random constant weights, `kernel/bench_solution.cpp` runs one case per")
L.append("`step`, `fuel/measure.py` reads the fuel of that step from `viobench.tools.runner.sandbox.Sandbox` (wasmtime 50, the harness's own engine")
L.append("configuration). Per-row fuel = (fuel(2R rows) - fuel(R rows)) / R on a 40-pixel-wide output row; fuel/MAC uses the real (unpadded) multiply-adds.")
L.append("Fuel is deterministic (repeat runs identical). `viobench check` passes on the bench wasm. Every op is bit-exact against the PyTorch integer")
L.append("reference (`fuel/verify.py`: 77 ops x 25 random inputs, 0 mismatches; a negative control with one weight changed by 1 is detected).\n")
L.append("Build: `-O3 -msimd128 -mrelaxed-simd -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mno-bulk-memory -mno-bulk-memory-opt`.\n")
L.append("## Headline numbers\n")
L.append("| op | precision | fuel / MAC |\n|---|---|---:|")
def rng(pred, key=5):
    v = [r[key] for r in rows if pred(r[0]) and r[key] is not None]; return f"{min(v):.2f} - {max(v):.2f}" if v and min(v) != max(v) else (f"{v[0]:.2f}" if v else 'n/a')
H = [("3x3 conv (Cin >= 16)", "int16 x int16, i32x4.dot_i16x8_s", lambda n: n.startswith('conv3x3_A16') and 'memw' not in n),
     ("1x1 conv (Cin >= 16)", "int16 x int16", lambda n: n.startswith('conv1x1_B16') and 'memw' not in n),
     ("3x3 conv (Cin >= 16)", "int8 x 7-bit, relaxed dot (16 MACs / instruction)", lambda n: n.startswith('conv3x3_B8_') or n.startswith('conv3x3_A8_') and 'memw' not in n),
     ("1x1 conv (Cin >= 16)", "int8 x 7-bit, relaxed dot", lambda n: n.startswith('conv1x1_B8_') and 'memw' not in n),
     ("1x1 / 3x3 conv", "same int8 weights, plain SIMD128 fallback", lambda n: '_B8p_' in n),
     ("depthwise 3x3", "int16 Q15 (i16x8.q15mulr_sat_s, 16-bit accumulators)", lambda n: n.startswith('dw3x3_16')),
     ("depthwise 3x3", "int8 (i16x8.extmul, 16-bit accumulators, plain SIMD)", lambda n: n.startswith('dw3x3_8')),
     ("stem conv over 2 stacked frames", "int16 pair dot; 1 / 2 / 3 channels per frame", lambda n: n.startswith('stem')),
     ("1x1 / 3x3 conv", "f32x4 mul + add", lambda n: '_Bf_' in n), ("depthwise 3x3", "f32x4", lambda n: n.startswith('dw3x3_f'))]
for a, b, p in H: L.append(f"| {a} | {b} | {rng(p)} |")
L.append("\nReference points given in the brief: 2.75 fuel/MAC for f64x2 SIMD loops, 12.8 scalar.\n")
L.append("Why these numbers: fuel = wasm instructions, and `local.get`, `const` and `load` each count. One int16 dot step is `local.get input; v128.const")
L.append("weights; i32x4.dot_i16x8_s; i32x4.add` = 4 instructions for 8 MACs (0.5); the relaxed int8 step is `v128.const; local.get; relaxed_dot_add` = 3")
L.append("instructions for 16 MACs (0.19). The rest is per-output work (requantise, clamp, store) and per-pixel input loads. Two things are required to get")
L.append("there: weights as `static const` arrays inside fully unrolled templates (LLVM folds them to `v128.const`; from memory the same 3x3 conv costs")
L.append(f"{rng(lambda n: n == 'conv3x3_A16_32to32_memw')} instead of {rng(lambda n: n == 'conv3x3_A16_32to32')}), and accumulators kept as expression chains.\n")
L.append("**Relaxed SIMD**: the official sandbox instantiates and meters `-mrelaxed-simd` modules (verified locally, same `engine.py` as evaluations). The")
L.append("Results are deterministic because the 7-bit operand never has its top bit set (the only")
L.append("implementation-defined case of `relaxed_dot_i8x16_i7x16`). The same int8 weights run bit-identically on the plain-SIMD fallback (`-DENC_PLAIN`).\n")
L.append("## Fixed overheads\n")
L.append("| item | fuel |\n|---|---:|")
L.append(f"| empty step of the bench solution (ABI call, output write) | {fuel['empty']} |")
L.append("| per row-op call (loop setup) | ~6 |")
g = {r[0]: r for r in rows}
L.append(f"| requantise + clamp + store, per output value (inside the conv numbers above; from instruction counts, not measured separately) | int16 out ~1.6, 7-bit out ~1.1 |")
for n, t, k in (('read_green_160', 'input: green, 2x2 block sums -> 160x120 int16 (per frame)', 120), ('read_green_80', 'input: green -> 80x60 (central 2x2 of each 4x4 block)', 60),
                ('read_rgb_160', 'input: R, G, B -> 160x120 (stored as R,G,B,0)', 120), ('read_rgb_80', 'input: R, G, B -> 80x60', 60)):
    L.append(f"| {t} | {g[n][4] * k:,.0f} |")
L.append(f"| learned colour mix 3->1 on top of the RGB read, 160x120 / 80x60 | {g['mix3to1_160'][4] * 120:,.0f} / {g['mix3to1_160'][4] * 30:,.0f} |")
L.append(f"| learned colour mix 3->2, 160x120 / 80x60 | {g['mix3to2_160'][4] * 120:,.0f} / {g['mix3to2_160'][4] * 30:,.0f} |")
L.append("| 2x2 max pool / avg pool / nearest x2 / bilinear x2 / hard-swish / add, per output value | 0.8-1.7 / 0.8-2.2 / 0.35-0.7 / 2.1 / 1.9 / 0.6-0.9 |")
L.append("\nReading three channels instead of green costs +80 k fuel per frame at 160x120 and +33 k at 80x60 (inside whole networks the readers measure")
L.append("53 k / 19 k for green and 127 k / 42 k for RGB); the larger cost of colour is the first convolution (3x the MACs of a green stem), see LADDER.md.\n")
L.append("## Full table\n")
L.append("| case | op | precision | MAC / row | fuel / row | fuel / MAC | fuel / output value | fixed |\n|---|---|---|---:|---:|---:|---:|---:|")
for r in rows: L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:,} | {r[4]:,.0f} | {('%.3f' % r[5]) if r[5] else ''} | {r[6]:.2f} | {r[7]:.0f} |")
(ROOT / 'fuel' / 'FUEL.md').write_text('\n'.join(L) + '\n')

# ---------------------------------------------------------------- ladder
M = ["# Student ladder (measured fuel, official sandbox)\n"]
M.append("All students are early-fusion pair networks (current + previous frame into the stem, each frame in its own buffer, no copy), int8 weights on")
M.append("7-bit activations (int16 only in the stem and the head), depthwise-separable blocks, ReLU. Specs: `ladder.py`. Generated C++: `quant/netgen.py`.")
M.append("Every network below was built with random weights, run in the official sandbox, compared layer by layer with the PyTorch integer reference")
M.append("(`fuel/netbench.py`, 6 random frame pairs: bit-exact for all), and passes `viobench check`. Fuel does not depend on the weight values.\n")
M.append("| student | input | layers | output grid | MACs | weights | fuel / evaluation (relaxed SIMD) | fuel/MAC | plain-SIMD fallback | reader share |\n|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
order = ['S0', 'S1', 'S2', 'S3']
lad = []
for s in order:
    d = nets.get((f'{s}_g', False)); p = nets.get((f'{s}_g', True))
    if not d: continue
    M.append(f"| {s} (green) | {d['input'][0]}x{d['input'][1]} x 2 frames | {len(d['per_layer']) - 1} | {d['out_grid'][0]}x{d['out_grid'][1]} | {d['macs']:,} | {d['weights']:,} | **{d['fuel_full']:,}** | {d['fuel_full'] / d['macs']:.3f} | {p['fuel_full']:,} | {d['fuel_reader']:,} |")
    lad.append([s, f"{d['input'][0]}x{d['input'][1]}", len(d['per_layer']) - 1, f"{d['out_grid'][0]}x{d['out_grid'][1]}", d['macs'], d['weights'], d['fuel_full'], p['fuel_full'] if p else None,
                d['slices']['2']['worst'], d['slices']['4']['worst'], d['slices']['8']['worst']])
M.append("\nLayer lists (channels):")
M.append("- **S0** (target 0.3 M): stem 4x4 stride 4 (2 -> 16) at 20x15; depthwise 3x3 + 1x1 (16 -> 32); head 1x1 (32 -> 8).")
M.append("- **S1** (target 1 M): stem 2x2 stride 2 (2 -> 16) at 40x30; stride-2 block to 32 at 20x15; 4 blocks of 32; head.")
M.append("- **S2** (target 4 M): stem 2x2 s2 (2 -> 16) at 80x60; stride-2 block to 32 at 40x30; 2 blocks of 32; stride-2 block to 64 at 20x15; 2 blocks of 64;")
M.append("  1x1 to 32, nearest x2, add the 40x30 skip, 1 block of 32; head at 40x30.")
M.append("- **S3** (target 15 M): stem 2x2 s2 (2 -> 16) at 80x60; block to 32 at 80x60; stride-2 block to 64 at 40x30; 3 blocks of 64; stride-2 block to 128 at")
M.append("  20x15; 3 blocks of 128; 1x1 to 64, nearest x2, add skip, 1 block of 64; head at 40x30.")
M.append("- Head (inference): 8 int16 channels per grid cell: log metric depth, depth log-sigma, flow u, v, flow log-sigma, validity logit, relative log")
M.append("  depth, keypoint score. All other task heads exist only in training.")
M.append("- A pair network evaluated less often than every frame also reads the frame before each evaluation (+ one reader: 19 k at 80x60, 53 k at 160x120),")
M.append("  unless it shares the estimator's existing 160x120 green image.\n")
M.append("## Scheduling in the estimator\n")
M.append(f"The reference submission's worst frame is {REF_WORST / 1e6:.1f} M fuel (five ensemble members under a per-frame scheduler cap). One network is shared by all")
M.append("members. `enc_run(frame, i0, i1)` executes work items (rows, layer after layer) and can stop anywhere, so one evaluation is cut into K")
M.append("contiguous slices of equal measured fuel, one per frame; the input is read on the first slice and the outputs are used K frames later")
M.append("(depth prior / noise of tracks still alive; for the LK start the latency must be 1). The slice adds to every frame, so the worst frame grows by")
M.append(f"the worst slice. Rule: a change pays only if ATE gain % > {RULE} x fuel increase %.\n")
M.append("| student | K = 1 (every frame) | K = 2 | K = 4 | K = 8 |\n|---|---|---|---|---|")
for s in order:
    d = nets.get((f'{s}_g', False))
    if not d: continue
    cells = []
    for K, f in ((1, d['fuel_full']), (2, d['slices']['2']['worst']), (4, d['slices']['4']['worst']), (8, d['slices']['8']['worst'])):
        inc = 100 * f / REF_WORST; cells.append(f"{f / 1e6:.3f} M: +{inc:.1f} % fuel, needs > {RULE * inc:.2f} % ATE")
    M.append(f"| {s} | " + " | ".join(cells) + " |")
M.append("\nMeasured worst slices exceed fuel/K by 1-2 % for S1-S3 and by 2-11 % for S0 (its rows are coarser work items). With the plain-SIMD fallback multiply the fuel by 1.4 (S0), 1.6 (S1),")
M.append("1.7 (S2), 2.0 (S3).\n")
M.append("Reading: the fuel rule is lenient for S0-S2 (a 1 M-fuel network every 4th frame needs only +0.15 % ATE). The binding question is whether a network")
M.append("output gives any ATE gain that can be told from noise on the dev flights; the downstream test (Phase 3) decides that, not the fuel table.\n")
M.append("## Input colour at equal architecture (measured)\n")
M.append("| student | green | RGB into the stem | learned mix 3->1 | learned mix 3->2 |\n|---|---:|---:|---:|---:|")
for s in order:
    c = [nets.get((f'{s}_{ch}', False)) for ch in ('g', 'rgb', 'mix1', 'mix2')]
    if not c[0] or not any(c[1:]): continue
    M.append(f"| {s} | {c[0]['fuel_full']:,} | " + " | ".join((f"{x['fuel_full']:,} (+{100 * (x['fuel_full'] / c[0]['fuel_full'] - 1):.0f} %)" if x else 'n/a') for x in c[1:]) + " |")
M.append("\nFor the colour ablation at equal measured fuel the green variant gets extra 20x15 / 40x30 blocks until it matches the colour variant's fuel")
M.append("(one block of 32 channels at 20x15 = 158 k fuel, at 40x30 = 621 k); the exact equal-fuel specs are fixed when the students are trained.")
(ROOT / 'LADDER.md').write_text('\n'.join(M) + '\n')
print('wrote', ROOT / 'fuel' / 'FUEL.md', ROOT / 'LADDER.md')

if '--wandb' in sys.argv:
    import wandb
    run = wandb.init(project='vio-encoder', group='student', name='student-fuel-v1', job_type='fuel', id='student-fuel-v1', resume='allow',
                     config=dict(reference_worst_frame=REF_WORST, rule=RULE, sandbox='official viobench sandbox (wasmtime 50)', exactness='bit-exact vs PyTorch integer reference'))
    t = wandb.Table(columns=['case', 'op', 'precision', 'mac_per_row', 'fuel_per_row', 'fuel_per_mac', 'fuel_per_output', 'fixed'], data=rows)
    cols = ['student', 'input', 'layers', 'out_grid', 'macs', 'weights', 'fuel_relaxed', 'fuel_plain_simd', 'worst_slice_K2', 'worst_slice_K4', 'worst_slice_K8']
    t2 = wandb.Table(columns=cols + ['fuel_increase_pct_K1', 'ate_gain_needed_pct_K1', 'fuel_increase_pct_K4', 'ate_gain_needed_pct_K4'],
                     data=[r + [100 * r[6] / REF_WORST, RULE * 100 * r[6] / REF_WORST, 100 * r[9] / REF_WORST, RULE * 100 * r[9] / REF_WORST] for r in lad])
    crow = []
    for (n, plain), d in sorted(nets.items()): crow.append([n, 'plain' if plain else 'relaxed', d['macs'], d['weights'], d['fuel_full'], d['fuel_reader'], d['exact'], d['check_ok']])
    t3 = wandb.Table(columns=['network', 'simd', 'macs', 'weights', 'fuel', 'reader_fuel', 'bit_exact', 'viobench_check'], data=crow)
    run.log({'fuel_per_mac': t, 'student_ladder': t2, 'networks_measured': t3})
    for r in lad: run.summary[f'fuel/{r[0]}'] = r[6]
    run.finish()
