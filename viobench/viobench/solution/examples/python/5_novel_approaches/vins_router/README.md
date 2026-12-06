# vins_router: routed / re-weighted vins_fast ensembles

Copy of `../vins_hi` (ensemble of vins_fast members, one wasm) with `solution.cpp` taken from `../vins_mid` (vins_fast of
2026-12-03 01:13 + the ensemble flags `ENS_MEMBER` / `ENS_NO_MEM`; it has the refitted cost-model flags `PIPE_EFIX`,
`PIPE_VALVE`, `PIPE_BAL`, `PIPE_FXM`, `CU_*`). Host replay of vins_hi_e5's member list built here gives the same results as
`vins_hi_e5` (paired difference 0.000).

Question: can an ensemble do better than the plain mean of near-identical members, by routing (weighting or selecting members
per flight regime, or by their agreement), at about the same worst-frame fuel?

## Files
- `make_ens.py OUT.cpp [--fuse F] "FLAGS m0" "FLAGS m1" ...`: as in vins_hi, plus
  - `--fuse mean` (default, = vins_hi), `cons:TAU` (weight 1 / (1 + E_k / mean E), E_k = moving average over TAU frames of
    member k's squared distance to the members' mean position), `speed:V0:V1:G` and `depth:Z0:Z1:G` (members with prefix
    `w1:` / `w2:` get weight G in the slow / large-scene regime, judged by the members' mean running speed or adapted depth-prior
    centre).
  - host builds: environment variable `ENS_DUMP=file` writes every member's position and regime signals per frame
    (for offline fusion studies).
- `solution.cpp`: new flags `PIPE_T0`, `PIPE_K0` (default off; default build byte-identical): during the first `PIPE_T0`
  frames the scheduler caps are `PIPE_K0` x `PIPE_CAP` / `PIPE_VCAP`. Ensemble members start in step, so their start-up
  overshoots fall on the same frames; this removes those start-up peaks.
- `build_ens.sh`, `build_list.sh`, `build_host.sh`, `build_wasm.sh`: as in vins_hi (host binaries are named `host_vr_NAME`).

## Results
Unaligned ATE (m), host replay (= sandbox). Development flights (156: s3 rooms/warehouses/forests 40, stage-2 dev 52, realistic
camera rd-* 64) were used for every choice; test flights (273: s3 test 48, s4 big scenes 16, stage-2 test 144, realistic camera rt 56,
EuRoC 9) were run once, for three configurations fixed beforehand. Fuel: official sandbox, 6 fuel episodes (room, warehouse, forest).

### Routing (weights per flight regime or per member health): no gain
- Member dumps of 53 configurations on the development flights (vins_hi's 16 members; slow-flight members KF_MAXGAP_SLOW / NOISE_ADAPT;
  large-scene members with deeper / wider depth priors; members with the refitted cost model at several caps).
- A member's advantage in a regime does not repeat on other flights: correlation of the large-scene advantage between the s3 and
  the rd flights 0.03; of the slow-flight advantage between rd rooms and rd large scenes -0.16; even overall member quality
  correlates only 0.30 between halves of the flights. So there is nothing for a regime router to use.
- Specialists swapped into the 5-member ensemble (slow switch, noise adaptation, deeper depth range, wider depth prior, room-only
  depth range, longer keyframe gap): all within +-0.01 of the plain ensemble (0.498). The s3 agile flights are all fast
  (running speed >= 0.47 m/s), so speed routing never acts on them.
- Consistency weighting (`cons:TAU`, down-weights members far from the others): -0.005 (se 0.003) on development flights, all of
  it on slow realistic-camera rooms; s3 sets unchanged (+-0.5 %). Not adopted. Reset-based weights: no member resets.

### Cheaper members (same plain mean, five members: base, MAX_FEATS 40, SIG_PX 0.8, WIN 13, DPF_Z0 2.6)
| Build | Member family | Worst frame (p99.9) | Dev 156 | Test 273 vs vins_hi_e5 (better) | s3 + s4 test, weighted (rooms 1/2, wh 1/4, forest 1/4) |
|---|---|---:|---|---|---|
| vins_hi_e5 | x155 cost model, cap 1.55 M | 7.79 M | 0.498 | 0.469 | 0.342 |
| `vins_router_flf.wasm` | refitted cost model, cap 1.55 M | 7.54 M (7.48 M) | 0.506 | 0.465, -0.004 +- 0.009 (132/273) | 0.334 (x0.975) |
| `vins_router_f13.wasm` | refitted, cap 1.3 M, PIPE_MAX 5 | 6.36 M (6.31 M) | 0.496 | 0.476, +0.007 +- 0.009 (134/273) | 0.352 (x1.029) |
| `vins_router_f11.wasm` | refitted, cap 1.1 M, PIPE_MAX 5 | 5.47 M (5.44 M) | 0.516 | 0.489, +0.020 +- 0.011 (115/273) | 0.356 (x1.041) |
All three use `PIPE_T0=60 PIPE_K0=0.9` (without it the f11 ensemble peaked at 5.72 M in frames 21-45, when all members are still in
step). Single members: worst frame 1.59 / 1.35 / 1.17 M (vins_fast_s3 1.72 M); mean development ATE of the five single members
0.583 / 0.607 / 0.620 (x155 members 0.588). Rebuild: `./build_router.sh wasm flf|f13|f11 NAME`.

Per test group (test vs vins_hi_e5): flf: s3 rooms +0.007, s3 warehouses +0.012, s3 forests +0.005, s4 warehouses -0.088,
s4 forests -0.027, stage-2 +0.006, rt -0.019, EuRoC -0.040. f13: +0.008, +0.033, -0.033, -0.014, +0.062, -0.000, +0.028, -0.020.
f11: +0.015, +0.036, -0.033, +0.061, -0.010, +0.020, +0.035, -0.034. Worst five flights are unchanged (s3 rooms ~0.42,
stage-2 1.2-1.4, rt 4.3-4.6: slow large-scene scale failures shared by all members).

### Conclusion
Routing does not help: vins_fast's member-to-member differences are chaos, not regime skill. Lower member caps trade accuracy for
fuel (f13: -18 % fuel, +1.5..3 % ATE; f11: -30 % fuel, +4 % ATE); neither dominates vins_hi_e5, they
are other points on the same trade-off curve. `vins_router_flf` is the same accuracy as vins_hi_e5 within noise at -3 % worst-frame fuel: a small, safe improvement.

### Not tried
Shared front end (one feature tracker for members that differ only in the back end; tracking is ~20-30 % of a member's fuel),
and a shared per-frame fuel budget across members (the sum's worst frame is 1.14-1.18 x its mean; flattening it fully would save
at most ~10 %).
