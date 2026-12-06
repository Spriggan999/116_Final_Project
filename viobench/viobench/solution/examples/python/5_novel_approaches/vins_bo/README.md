# vins_bo: Gaussian-process Bayesian optimisation of vins compile-time flags

Snapshot of `../vins_fast` (solution.cpp, vmap.inc, hostsimd/, weights, build scripts, mini/) taken on 2026-12-03 00:52, so
that builds here are not affected by later edits there. Host binaries: `./build_host.sh NAME` -> `host_vbo_NAME`,
`mini/build_host.sh NAME` -> `host_vbomini_NAME`. Checked: the reference builds are byte-identical to the vins_fast twins
(mini `_lf`, vins_fast `_lf`, vins_fast s3); the mini wasm built here equals `vins_mini_s3_lf.wasm` apart from the name section.

## Method (`bo.py`)
- 10 continuous flags that leave the fuel schedule alone, searched on a log scale: `SIG_PX`, `HUBER`, `OUT_PX`, `SIG_ACC`,
  `SIG_GYR`, `BIAS_FLOOR_G`, `BIAS_FLOOR_A`, `DPF_SIG`, `DPF_ADAPT`, `VP_K` (ranges in `bo.py`). Scheduler / cost-model flags
  (`PIPE_*`, `CU_*`, `MAX_FEATS`, `DETECT_CELLS`) stay at the reference values.
- One evaluation = host build (wasm SIMD emulated lane by lane: same ATE as the sandbox) + replay of 172 development flights
  (simulated rooms / warehouses / forests with blur and varied FoV, larger warehouses and forests, realistic-camera flights of
  all speed tiers, agile rooms). About 15-25 s.
- Objective J = weighted mean of per-flight log unaligned ATE (rooms 0.5, warehouses 0.25, forests 0.25), so single blow-ups
  do not dominate; dJ against the reference is a mean log ratio.
- GP surrogate (scikit-learn): Matern 5/2 with ARD length scales on the unit cube + learned white noise; targets capped at
  reference + 0.3. Acquisition: expected improvement over the best posterior mean of the evaluated points (noisy EI), every
  8th evaluation the posterior-mean minimum. 16 Sobol initial points; noise measured with 5 tiny (1e-7) perturbations of
  the reference.
- Resumable: every evaluation is appended to `logs/<model>.jsonl`; per-flight results are cached per configuration.
- The best configurations are scored once on separate test flights (paired against the reference).

`python bo.py mini|fast run --budget N`, `python bo.py mini|fast report`, `python bo.py MODEL eval --flags "..." --sets test --name X`.

## Results (mean unaligned ATE, host replay = sandbox; paired against the reference build)
Test flights were scored once per candidate, after the choice was made on the development flights.

### vins_fast s3 (base: x155 pipeline + `-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2`)
100 evaluations (5 noise, 16 initial, 79 GP-guided). Objective noise (tiny perturbations of the reference): sd 0.007 in J.
The reference sits on a plateau; the GP optimum (posterior dJ -0.070 +- 0.005) is a lower pixel noise with a tighter Huber
threshold (SIG_PX 0.45, HUBER 0.57 -> 0.26 px), a looser outlier kill (OUT_PX 1.8), lower accelerometer noise (SIG_ACC 0.18),
a lower accel-bias floor and a slightly tighter depth prior. BIAS_FLOOR_G, DPF_ADAPT and VP_K were irrelevant (ARD).

`vins_fast_s3_bo.wasm` = base + `-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_ACC=0.18 -DSIG_GYR=0.068 -DBIAS_FLOOR_G=0.0011
-DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8` (rounded posterior optimum).

| Flights | n | reference | bo | difference (se) | better |
|---|---:|---:|---:|---|---:|
| Dev (geometric, J) | 172 | | | dJ -0.047 (3 runs vs 6) | |
| Dev (mean ATE, weighted) | 172 | 0.595 | 0.592 | ~0 | |
| Test: simulated rooms, blur + FoV | 32 | 0.252 | 0.243 | -0.009 (0.022) | 15/32 |
| Test: simulated warehouses | 8 | 0.558 | 0.613 | +0.055 (0.134) | 5/8 |
| Test: simulated forests | 8 | 0.563 | 0.431 | -0.132 (0.082) | 6/8 |
| Test: agile rooms | 144 | 0.344 | 0.332 | -0.012 (0.016) | 90/144 |
| Test: EuRoC machine hall | 9 | 0.272 | 0.218 | -0.055 (0.030) | 5/9 |
| Test: realistic camera, all speed tiers | 56 | 1.304 | 1.335 | +0.031 (0.195) | 35/56 |
| Test: all | 257 | 0.552 | 0.547 | -0.005 (0.044) | 156/257 |

Mean log ratio on all test flights -0.066 (se 0.028): the typical flight improves (61 % of flights, median 0.264 -> 0.245 without
the realistic-camera set), but the mean hardly moves because the lower accelerometer noise blows up one flight of the
noisiest IMU tier (4.9 -> 14.5 m). Fuel (official sandbox, 15 episodes: 6 simulated + 9 EuRoC): worst frame 1.786M vs 1.723M
(one start-up frame of one EuRoC flight; same p99 1.571M, mean 1.269M; simulated episodes 1.666M vs 1.718M).

### vins_mini s3_lf (stopped at 71 evaluations)
The search moved to the same region (SIG_PX 0.45, HUBER 0.6, OUT_PX ~2.2, SIG_ACC ~0.23, DPF_SIG ~3, VP_K 0.6), dev J -0.096.
Test (257): mean 0.920 -> 0.889 (-0.031, se 0.048), 132/257 better; realistic-camera flights much better (-0.2..-0.7 m per
kind), agile rooms worse (+0.085, se 0.044, 64/144). Not adopted. (Its objective weighted the 64 realistic-camera dev flights
by flight count; the vins_fast run averages the flight sources within each scene kind instead.)
