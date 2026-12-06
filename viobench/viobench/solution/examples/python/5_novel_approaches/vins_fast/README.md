# vins_fast: vins_pipe_edge with ~38% less worst-frame fuel

**Server (uploaded Sat 11/21): 12/12 flights, mean ATE 0.300 m, Sim(3) 0.166 m, max fuel 1.7M (p95 1.5M).**

Built on Yash's `../vins` (vins_pipe_edge); his folder is unchanged. Same estimator; the changes are fuel engineering and scheduling.

## Results (local, unaligned ATE / max fuel of any frame)
| Build | 32 fast flights | 38 normal flights | all 70 |
|---|---|---|---|
| vins_pipe_edge (original) | 0.436 m @ 2.77M | 0.659 m @ 2.73M | 0.557 m @ 2.77M |
| exact-only build (same outputs as original) | 0.436 m @ 1.89M | 0.659 m @ 1.93M | 0.557 m @ 1.93M |
| **vins_fast_x155.wasm** (this folder, uploaded) | **0.385 m @ 1.71M** | **0.618 m @ 1.71M** | **0.511 m @ 1.71M** |
ATE differences of about ±0.03 between configurations are noise (chaotic trajectories); the fuel cut is real.

## Key fact about fuel
Fuel = 1 per wasm instruction, *including* local.get/set, i32.const and address adds; bulk memory ops (memory.fill/copy)
cost about 1 per byte. So the wins come from fewer stack-machine instructions per useful operation.

## Changes (all `#define` switches in solution.cpp; defaults = this build)
Bit-identical (same outputs as the original):
- Compiler flags: `-mllvm -disable-lsr` (loads use constant offsets), `-mllvm -unroll-threshold=3000`, `-mno-bulk-memory -mno-bulk-memory-opt`.
  Alone: -17% mean fuel.
- MEM_OWN: own SIMD memset/memcpy/memmove (bulk memory ops cost ~1 fuel/byte).
- CHOL8: Cholesky columns 8 rows per pass, 8 elements per iteration (~3.1 fuel per multiply-add, was ~4.3).
- BASE_FUSE, NO_UPPER0: prior copy + gradient in one SIMD pass; no zeroing of the unused upper triangle.
- FEAT_FAST: feature 6x6 blocks in SIMD. SCHUR_FAST / SCATTER_FAST (earlier), SIMD Schur compaction.
- DET_FAST: corner pretest and scores from exact integer SIMD sums (load8_lane gathers).
- TPL_FAST 2: SIMD template stores; LK reuses the converted patch while the integer position is unchanged.
Same maths, not bit-identical:
- VARPRO_FAST: inverse-depth refinement with the camera point affine in 1/lam (precomputed per observation).
- Cost model recalibrated to the new code (CU_* in build_wasm.sh; fit with a per-group regression), PIPE_CAP 1.55M,
  PIPE_MAX 4 (rare heavy solves may take 4 frames).
Tried and not kept: skyline Cholesky (frames-first or theta-p / v / shared order: -2% only), f32 template sums,
PIPE=3 (-16% fuel but +20% ATE), lower caps (1.45-1.50M: ATE worse).

## z145/ (not uploaded)
x155 + bit-identical SIMD map search (`vmap.inc` with `MAP_SIMD`), skyline Cholesky (`SKYLINE=1`, theta-p / v / shared order),
float template sums (`TPL_FAST=3`), recalibrated costs, cap 1.45M. Local: 0.544 m @ 1.64M (fast 0.433, normal 0.638).

## Build
`./build_wasm.sh $PWD/out.wasm` (defaults: `WS=../../../..`, the wasi-sdk of `../evaluate.py`; or set `WS`, `CLANG`)
(needs a clang that knows `-mno-bulk-memory-opt`, LLVM 20+; wasi-sdk with clang 23 was used.)

## Learned depth prior (NN_DEPTH, 2026-11-22, rejected)
Idea: vins sets scale on slow flights from a fixed room-depth prior (every feature: ln depth ~ N(ln 2.2 m, 1)); on the
start-up blow-up flight (agile-hard-dev Train-64-0001: 7.56 m for x155) the prior centre alone decides between 1.1 m
and 10 m. A small MLP predicts each corner's log depth (centre of its prior) from its elevation below the horizon
(gravity estimate), camera pitch, image position, template texture and contrast, FOV (and, `NN_WSET=0`, speed and height).
- Data: host log of each new window feature (`VINS_DLOG=path`) on 108 training flights (train-*, normal-dev2,
  bias3-xfast), triangulated with ground-truth poses (0.52 px median reprojection); 71k training corners.
- Fit (numpy, Gaussian NLL, 14 -> 16 tanh -> mean, log sigma): held-out log-depth error 0.436 vs 0.524 for the best
  constant (linear 0.441); without speed and height (`NN_WSET=3`, 11 inputs) 0.457.
- Closed loop (`-DNN_DEPTH=2 -DNN_OFF=0.2`), paired against x155 with the same runners:

| | x155 | + learned prior | Paired difference |
|---|---:|---:|---|
| Selection (187, host) | 0.392 / median 0.291 | 0.357 / 0.265 | -0.035; without the blow-up flight -0.009 (se 0.014) |
| Test (144, host) | 0.332 | 0.320 | -0.013 (se 0.013), 70/144 better |
| Held-out hard / extreme / windy (sandbox) | 0.514 / 0.983 / 0.344 | 0.541 / 1.130 / 0.391 | +0.074 (se 0.043), 17/48 better |
| Geometry-only net, dev levels (sandbox, 64) | | | +0.075 (se 0.039), 29/64 better |
| mini + learned prior: test / held-out | 0.510 / - | 0.488 / - | -0.022 (se 0.018) / +0.065 (se 0.117), 22/48 |

Speed was the strongest depth predictor (corr +0.28: in the normal flights faster flights are in larger rooms), which
does not hold on the difficulty levels; without it the gain on selection is gone and the dev levels are still worse
(the elevation input depends on the gravity estimate, which degrades with wind and IMU noise). Worst-frame fuel is
unchanged (the net runs once per new feature). All `NN_*` flags default off; the default build's code is identical
to the committed x155 (only the wasm name section differs).

## Scheduler fuel fixes (2026-11-22): x155 1.745M -> 1.624M, mini 0.604M -> 0.558M worst frame, same accuracy
Diagnosis from sandbox fuel joined with host logs of the planner (`VINS_PLOG`, bit-identical replay):
- `PIPE_LA=0` (look-ahead): `sc_work` started a unit whenever the estimate was below the frame's target, so a large
  indivisible unit (system build ~220k, solve ~175k, marginalization build ~256k / prep, drop) could end far above it;
  x155's worst frame was the middle frame of the 3-frame cycle of the first marginalization (frame ~50, 1.745M). On
  frames before the cycle's last, such a unit now waits when it would end above the target. Same chain, same order:
  ATE changes only at the 0.001 m level (a solve can land one frame later). x155 dev flights 1.745M -> 1.678M.
- `PIPE_LX=1 PIPE_CAPX=1.50` (learned cycle length): the remaining worst frames are the last frame of 2-frame cycles
  (planned level fits the cap, the remainder does not). A linear model of that frame's overshoot from what the
  planner knows (chain estimate, fixed work, tracks, cells, map tries, marginalization, window size) is fitted on
  sandbox fuel of agile-hard-dev (validation agile-xfast-dev: error sd 49k -> 22k); a 2-frame cycle predicted above
  1.50M gets 3 frames (~25% of 2-frame cycles).
- `PIPE_FXP=1` (mini): at start-up mini's 4-frame cycle planned its later frames' fixed work from the previous cycle
  (fewer tracks: ~104k assumed vs ~200k), so frame 12 inherited a 413k remainder (0.60M on every flight). The planner
  now uses at least CU_MID / CU_PHL + CU_TRACK x live tracks.

Paired against the originals, same runners (test = 144 flights host replay; levels = official sandbox, 16 per level):

| | Worst frame (all flights run) | Test ATE | Held-out hard / extreme / windy |
|---|---:|---:|---|
| x155 | 1.745M | 0.332 | 0.514 / 0.983 / 0.344 |
| x155 + `PIPE_LA=0 PIPE_LX=1 PIPE_CAPX=1.50` | **1.624M** | 0.323 (-0.009, se 0.013) | 0.595 / 0.786 / 0.389 (-0.024, se 0.048, 24/48) |
| mini m1 | 0.604M | 0.510 | 1.202 / 1.700 / 0.487 |
| mini + `PIPE_LA=0 PIPE_FXP=1` | **0.558M** | 0.500 (-0.010, se 0.019) | 1.219 / 2.041 / 0.540 (+0.138, se 0.147, 20/48; mini flights swing +-2-3 m) |

Area estimate (our conversion): x155 + mini 7.06% -> 7.23%. Build: `./build_wasm.sh OUT -DPIPE_LA=0 -DPIPE_LX=1
-DPIPE_CAPX=1.50`; mini: its build script with `-DPIPE_LA=0 -DPIPE_FXP=1`. The look-ahead alone does not change mini's
worst frame (start-up remainder); `PIPE_LX` is fitted to x155's costs (not used for mini, whose cycles are mostly at
PIPE_MAX=4).

## Host replay (bit-identical to the sandbox, ~0.4 s per flight)
`hostsimd/wasm_simd128.h` emulates the wasm SIMD intrinsics lane by lane; `./build_host.sh NAME [-D..]` builds
/tmp/learned-<uid>/bin/host_vfast_NAME with x155's settings, `mini/build_host.sh NAME` the m1 settings
(host_vmini_NAME). Checked: same ATE as the sandbox on 4 + 2 flights. Use with `../hosttools/hosteval.py`.

## CMA-ES noise weights (LEARN_P, LP_GATE, 2026-11-22, not adopted)
9 log multipliers, each a constant + slope on running speed (pixel noise, depth-prior sigma and centre, accel and gyro
noise, velocity prior, zero-velocity sigma, outlier threshold, bias floor; `lp_weights.h`). CMA-ES (learned/tools/search.py,
pop 14, 25 generations) on host replay of 108 training flights, each nominal and with IMU noise and bias x2.5
(`VINS_AUG`, host only); objective = mean ATE (capped 3 m) + mean harm against x155; checkpoint chosen on 79 choice
flights (gen 17). It learned: pixel noise x0.6, tighter depth prior (more so when fast), tighter velocity prior when
fast, looser outlier test when fast. `LP_GATE=1` applies the weights only when the accelerometer noise measured online
(successive differences) exceeds 1.3-1.8x nominal; on nominal flights it is identical to x155.

| Paired against x155 | Selection (187) | Dev levels (64, sandbox) | Test (144) | Held-out levels (48, sandbox) |
|---|---|---|---|---|
| CMA weights | -0.007, median 0.310 vs 0.291 | -0.080 (se 0.030), extreme -0.17, noisy -0.11 | - | - |
| CMA weights + fuel fixes | | | +0.017 (se 0.015), slow 'heldout' set +0.13 | -0.013 (se 0.065) |
| gated CMA weights + fuel fixes | = fuel fixes (gate off) | -0.059 (se 0.038), median -0.001 | = fuel fixes | -0.024 (se 0.057) |
| fuel fixes only | -0.012 | | -0.009 (se 0.013) | -0.024 (se 0.048) |

The dev-level gain does not carry over to the held-out houses (the extreme -0.18 / hard +0.08 swings there appear for
the fuel-only build too: chaos). The weights hurt normal flights (test 'heldout' set). Not adopted; all flags default off.

## Scheduler fixes for the worst frame (2026-12-03): `*_lf.wasm`
Per-frame sandbox fuel joined with host logs of the planner (`VINS_SCLOG`, new `VINS_FCLOG` with `-DFUEL_CNT=1`) showed that the
worst frames were not a heavy phase but planning errors of the cost model: the last frame of a 2-frame cycle (vins_fast) or of a
marginalizing 4-frame cycle (mini) received more than its share. New flags (all default off; default builds are code-identical):
- `PIPE_EFIX=1`: the chain estimate also counts the drop's prep/finish units when the prior has no rows to eliminate (about half
  of all cycles were underestimated by ~69k).
- `PIPE_FXM=1` (+ `CU_LK, CU_LKE, CU_TRI, CU_MSCAN`): a frame's fixed work counts LK iterations (also of tracks that die),
  triangulated observations and scanned map points, measured on the frame; `CU_FE`/`CU_FE_ON`: extra cost of an edgelet feature.
  Constants refitted by least squares on sandbox fuel (role constants, per track, per cell, ...).
- `PIPE_VALVE=1` (`PIPE_VCAP`, `PIPE_VMAX`): if a cycle's last frame would exceed PIPE_VCAP, the cycle gets one more frame.
- `PIPE_BAL=1`: the frame before a cycle's last balances its load against the last frame (starts a large unit when that lowers
  the larger of the two). `PIPE_FX0`: the planner's first guess of later frames' fixed work (default 6e5).
- `PIPE_LAIMU=1`: IMU-factor units take part in the look-ahead. `PIPE_MAXM`: longest planned cycle for marginalizing cycles.

Worst frame over 19 local episodes (6 simulated rooms / warehouses / forests with blur, 4 realistic-camera flights, 9 EuRoC MH),
and host-replay ATE differences against the unchanged builds (88 stage-3-like flights; mini also 144 + 120 other flights):

| Build | Worst frame | p99.9 | ATE difference |
|---|---:|---:|---|
| vins_fast_s3 -> vins_fast_s3_lf | 1.723M -> **1.592M** | 1.628M -> 1.574M | -0.007 (se 0.016); 144 flights -0.016 (se 0.012) |
| vins_mini_s3 -> mini/vins_mini_s3_lf | 0.560M -> **0.467M** | 0.531M -> 0.458M | +0.028 (se 0.029); -0.040 (se 0.042); -0.197 (se 0.103) |
| vins_mini_s3h -> mini/vins_mini_s3h_lf | 0.626M -> **0.561M** | 0.568M -> 0.509M | +0.040 (se 0.042); -0.034 (se 0.096) |

Builds (flags appended to the scripts' defaults):
- vins_fast_s3_lf: `-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2 -DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_BAL=1 -DPIPE_FXM=1 -DCU_PH0=-77747 -DCU_MID=-5270 -DCU_PHL=5816 -DCU_TRACK=3942 -DCU_CELL=906 -DCU_CFULL=10462 -DCU_SEARCH=145298 -DCU_LK=962 -DCU_LKE=2493 -DCU_TRI=476 -DCU_MSCAN=214 -DCU_F0=5663 -DCU_FM=494 -DCU_FE=1662 -DCU_FE_ON`
- mini/vins_mini_s3_lf: `-DPIPE_LA=0 -DPIPE_FXP=1 -DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=5 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2 -DPIPE_BAL=1 -DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_FX0=0 -DPIPE_MAX=5 -DPIPE_VMAX=6 -DDETECT_CELLS=10 -DPIPE_LAIMU=1 -DPIPE_VCAP=0.44e6 -DPIPE_FXM=1 -DCU_PH0=26265 -DCU_MID=25987 -DCU_PHL=2559 -DCU_TRACK=4061 -DCU_CELL=1474 -DCU_CFULL=11512 -DCU_SEARCH=58244 -DCU_LK=830 -DCU_LKE=1820 -DCU_TRI=527 -DCU_MSCAN=258 -DCU_F0=4337 -DCU_FM=583 -DCU_FE=811 -DCU_FE_ON`
- mini/vins_mini_s3h_lf: `-DPIPE_LA=0 -DPIPE_FXP=1 -DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=5 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2 -DNOISE_ADAPT=4 -DNA_KS=2.0 -DNA_KP=2.0 -DNA_KR=3.0 -DKF_MAXGAP_SLOW=40 -DKF_SLOW_V=0.45 -DMAX_FEATS=20 -DPIPE_BAL=1 -DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_VCAP=0.50e6 -DPIPE_VMAX=6 -DPIPE_FX0=0 -DPIPE_MAX=5 -DPIPE_FXM=1 -DCU_PH0=26265 -DCU_MID=25987 -DCU_PHL=2559 -DCU_TRACK=4061 -DCU_CELL=1474 -DCU_CFULL=11512 -DCU_SEARCH=58244 -DCU_LK=830 -DCU_LKE=1820 -DCU_TRI=527 -DCU_MSCAN=258 -DCU_F0=4337 -DCU_FM=583 -DCU_FE=811 -DCU_FE_ON`

The mini build also plans up to 5-frame cycles and scores at most 10 detection cells per frame (mini flights are chaotic:
null schedule perturbations move its means by 0.01-0.04 m). Did not help: the valve without the measured fixed-work model
(worst frame 1.74M), detection spread over all frames (`PIPE_DET=3`, unplanned spikes: 0.60M), 6-frame cycles (no lower
worst frame), a lower cap (vins_fast 1.50M: same worst frame, ATE +0.03; mini 0.40M: ATE +0.06), `MARG_FMAX 8` for mini.

## Cheaper fixed per-frame work (2026-12-03, round 2): `mini/vins_mini_s3_lf2.wasm`
New flags (default off; default builds code-identical): `EDGE_FAST=1` (edgelet normal and 1-D system in closed form from the
template's tensor sums; edgelet LK through the SIMD corner kernel), `IMU_PAIR=2` (pairs of IMU samples preintegrated as one step,
second accel rotated into the pair's frame), plus the existing `TPL_FAST=3`. Fixed per-frame work about -60k (IMU 31k -> 16.5k,
edgelet LK 36k -> 14k, template cuts -18k). The fixed-work constants were refitted and the caps lowered by the same amount
(PIPE_CAP 0.37M, PIPE_VCAP 0.39M), which keeps the cycle lengths. Exact flags: `/var/tmp/realism-94445/fuelwork/FLAGS_mini_lf2.txt`
(= vins_mini_s3_lf flags + `-DEDGE_FAST=1 -DIMU_PAIR=2 -DTPL_FAST=3 -DCU_PH0=11269 -DCU_MID=9406 -DCU_PHL=-7665 -DCU_TRACK=3243
-DCU_CELL=774 -DCU_CFULL=12408 -DCU_SEARCH=62291 -DCU_LK=854 -DCU_LKE=732 -DCU_TRI=705 -DCU_MSCAN=349 -DCU_F0=4208 -DCU_FM=581
-DCU_FE=1549 -DPIPE_CAP=0.37e6 -DPIPE_VCAP=0.39e6`).

| 19 local episodes (sandbox) | Worst frame | p99.9 | mean |
|---|---:|---:|---:|
| vins_mini_s3_lf | 466.8k | 458.2k | 384.3k |
| vins_mini_s3_lf2 | **422.0k** | 407.3k | 334.8k |

Host-replay ATE against vins_mini_s3_lf: 88 stage-3 flights +0.018 (se 0.030), 160 test + big-scene flights +0.009 (se 0.031),
141 realistic-camera flights +0.059 (se 0.051): within the run-to-run noise of this chaotic model (a pure rounding change gives
+0.05 on the last set). Also added, not used: `BASE_SPLIT` (prior copy in row chunks, bit-identical), `PIPE_NCUM`, `PIPE_VBAL`,
`PROF_MARK` (fuel profile marks). A cap of 0.36M lowers fuel a little more but costs ATE.

## Faster linear algebra kernels (2026-12-03): `vins_fast_s3_lf_k.wasm`
New flags (all default off; every default build is code-identical to its shipped wasm, host replays reproduce the references
with diff 0.000). The ideas, in order of fuel saved:
- `SKYLINE=1 SKY_ORDER=2 SKY_FAST=1` (+ `SKY_COST=1` for the scheduler): the GN system is factored on a permuted, padded copy.
  Order: frames newest first, each frame's v block and theta-p block alternating (v tp | tp v | ...), then frame 0's theta-p and v,
  the 8 shared states last. Velocities of frames >= 1 couple only to their neighbours (IMU factors), so eliminated early they fill
  little; newest-first keeps the band structure of the theta-p blocks (old frames rarely share features with new ones). Measured on
  321 dumped 11-frame systems (5 flights): the profile holds 93-124k multiply-adds instead of 204k (dense). Kernel details: rows are
  stored with 8 zero columns in front so every dot product starts on a 4-element boundary (no remainder loops); rows come in
  segments (3 v / 6 theta-p / 8 shared) with one profile start each; a column's eligible rows run in groups of 16/12/8/6/4/3/2/1
  sharing one SIMD load of the column chunk; the copy from H is by blocks with constant offsets (`skf_tr`/`skf_cp`: the compiler's
  own vectorization of the strided copy cost 4x more); the solve works by segments. Not bit-identical (another elimination order):
  solutions agree with the dense solve to ~1e-10 relative.
- `CHOL_SOLVE_FAST=1` (for builds without the skyline, e.g. mini): the GN step's triangular solves with SIMD rows (forward 4 rows
  per dot4s pass, backward row-oriented axpy 4 rows at a time) instead of the strided scalar column sums: n=107 151k -> 63.5k,
  n=53 ~40k -> 17k. Not used by the k build (the skyline has its own solve).
- `IMU_FAST=1` (SHARED_BIAS): the IMU factor with the 9 x 26 Jacobian stored by rows, M = Omega J and H = J^T M only over each
  column pair's nonzero rows (constexpr ranges, templates unrolled), two Hessian entries per SIMD multiply: ~37k -> ~20.5k per
  factor. Rounding-level (host check: H agrees to 4e-16 relative).
- `SCATTER_DIAG=1`, `FEAT_TRI=1` (bit-identical): feature Schur blocks on the diagonal scattered with SIMD pairs, and the
  anchor-anchor / k-k blocks computed only on and below the diagonal: feature units -6%.

Kernel fuel on the dumped systems (n = 107; wasm, per solve):

| | dense (shipped) | SKY_FAST |
|---|---:|---:|
| copy / build | - | 73k (max 82k) |
| Cholesky | 915k | 566k mean, 630k max |
| triangular solves | 151k | 65k |
| total | 1,066k | 705k mean, 770k max (-34% / -28%) |

The scheduler's constants: `CU_SKM/CU_SKR/CU_SKG/CU_SKC` per column (multiply-adds, rows, row groups, 1) as counted by the kernel,
`CU_SKE2/CU_SKE1/CU_SKN/CU_SK0` the planned total from the segments' profile widths (fit on kernel fuel, residual sd 8k), the
first plan of a cycle uses the last solve's ratio to the dense formula and is corrected after the copy; `CU_SKYB 6.2` (copy),
`CU_SOLVE 6.23 / CU_SOLC 17980` (solve unit), `CU_IMU 20500`. The cap was lowered until the planned cycles matched the shipped
build (2.57 frames on average, 57% of cycles >= 3 frames): PIPE_CAP 1.55M -> 1.265M.

Build: `./build_wasm.sh OUT $(cat FLAGS_fast_lf) -DSKYLINE=1 -DSKY_ORDER=2 -DSKY_FAST=1 -DSKY_COST=1 -DCU_SKYB=6.2 -DCU_SOLVE=6.23
-DCU_SOLC=17980 -DIMU_FAST=1 -DCU_IMU=20500 -DPIPE_CAP=1.265e6 -DSCATTER_DIAG=1 -DFEAT_TRI=1` (FLAGS_fast_lf = the
vins_fast_s3_lf flags listed above).

Whole model (per-frame fuel of 15 local flights: 5 EuRoC MH, 4 s3 rooms, 3 s3 warehouses, 3 s3 forests; fuelprof replay = the
sandbox's fuel), against vins_fast_s3_lf:

| Build | worst frame | p99.9 | p99 | mean |
|---|---:|---:|---:|---:|
| vins_fast_s3_lf | 1,607.5k | 1,578.2k | 1,550.9k | 1,275.3k |
| + skyline kernels, cap 1.35M | 1,434.2k | 1,394.1k | 1,366.7k | 1,146.2k |
| + IMU_FAST, cap 1.265M | 1,380.9k | 1,337.0k | 1,305.8k | 1,086.8k |
| **+ SCATTER_DIAG, FEAT_TRI = vins_fast_s3_lf_k** | **1,347.7k (-16.2%)** | **1,309.7k (-17.0%)** | 1,275.8k | 1,070.2k |

Official sandbox (msckf/sandbox_eval.py) on the 15 local fuel episodes (6 fuelzips + 9 EuRoC MH): worst frame 1,589,390 ->
**1,347,650 (-15.2%)**, p99.9 1,317,184, p99 1,274,533, mean 1,060,375; viobench check ok. Sandbox ATE on the 4 EuRoC episodes
run again: +0.013 (se 0.010).
Accuracy (host replay, paired against vins_fast_s3_lf = host_vfast_fw_v6; the k build's outputs equal the IMU_FAST build's, the
last two flags being bit-identical): 248 flights (test-144 + s3 rooms / warehouses / forests dev+test + s4 warehouses / forests)
+0.006 (se 0.011), 119/248 better. Noise reference: a pure rounding perturbation of vins_fast_s3_lf (SIG_PX 0.7 -> 0.70007)
gives +0.034 (se 0.019) on test-144, the skyline-only builds +0.018..+0.034: vins_fast_s3_lf sits at a lucky point of these sets.
Profile of a heavy frame after the change (per frame, mean): features (Schur build) ~200k, Cholesky ~180k, IMU factors ~68k,
prior copy ~47k, the skyline copy ~28k, solve ~33k; fixed per-frame work ~310k.

Not done / rejected: single-precision factorization with iterative refinement (Jacobi-scaled condition numbers 5e6..9e7: float
cannot converge), merging rows of ineligible segments into the kernel's row groups (wasted multiply-adds cost more than the
saved group overhead), skipping the copy of leading zero blocks (`SKF_SKIP`, -1%), two columns per pass (in wasm a reused load
costs as much as a new one: no saving per multiply-add, only the group overhead). The f64x2 inner loop is at ~5.5 wasm
instructions per two multiply-adds; what remains is per-group overhead (~250 fuel) and the copy.
