# vins_hiy: longer keyframe baselines on slow flights (`vins_hi_e5_k_os101_slow.wasm`)

Copy of `../vins_hix` (same scripts; host binaries are named `host_vhiy_NAME`, generated sources go to `/tmp/vhiy-<uid>-gen`).
New flags in `solution.cpp` and an option in `make_ens.py`, all default off. The default build is code-identical to
`../vins_hix/vins_hi_e5_k_os101.wasm` (llvm-strip md5 babdf403... for both), and its host twin reproduces `host_vhix_vfy_os`
exactly (diff 0.000 on 291 flights).

Question: on slow flights (true RMS speed < 0.45 m/s) the ensemble's error is dominated by the speed magnitude (true 1-s step
lengths halve their ATE). Why do slow flights lose scale, and can a change that only acts on slow flights recover part of it?
All numbers are mean unaligned ATE (m), host replay, paired per flight against vins_hi_e5_k_os101 (`host_vhix_vfy_os`).

## 1. Why slow flights lose scale
Reference ensemble, 80-83 slow dev flights (normal-dev, normal-dev2, realistic-camera rooms / big scenes at default speed):
- **Weak excitation.** RMS acceleration (ground truth, 0.5-s differences) is 0.16 m/s^2 on slow flights against 0.73-0.90 on
  faster ones: about 25x less IMU information on metric scale per second. The spread of the local scale (est/true length of
  2-s steps, sd of the log) is 0.20 on slow flights against 0.06-0.07 on faster ones; across flights it correlates with the
  acceleration (-0.61).
- **The error is speed noise, not a slow scale drift.** The local log scale is nearly white from window to window (lag-1
  autocorrelation 0.05-0.13 for 1 / 2 / 5-s windows; sd 0.28 / 0.23 / 0.15) and mean-reverting at long lags (-0.19 at 25-35 s).
  Per-flight constant scale removes only 0.494 -> 0.331; true 1-s step lengths 0.494 -> 0.264. An extra output scale on slow
  flights (offline grid) gains only 0.002.
- **It happens in cruise phases.** 1-s steps binned by the true velocity change over the step: |dv| < 0.05 m/s ratio 0.934
  (sd log 0.41); 0.05-0.1 0.972 (0.32); 0.1-0.2 0.987 (0.29); > 0.2 1.011 (0.25). With no acceleration the IMU cannot hold the
  scale, so it shrinks and wanders.
- **The window is short in time.** The sliding window covers only 2.2-2.3 s on slow room flights (keyframes by parallax,
  KF_PAR 0.03) against 1.9 s on agile flights (3x the speed); in big slow scenes the parallax threshold is never reached and the
  10-frame gap limit caps the window at 4.5 s. So the window seldom contains an acceleration that fixes the scale.
- **Not the velocity prior's pull.** A weaker or stronger zero-mean velocity prior floor on slow flights (`VPMIN_SLOW` 1.2 / 0.6)
  changes the slow-flight ATE by +0.006 / -0.005; tighter accelerometer noise (`SA_SLOW 0.7`) -0.003, tighter accel-bias floor
  (`BFA_SLOW 0.5`) +0.004. The depth prior does matter (tighter `DPF_SLOW 0.7`: rooms better, big scenes much worse).

## 2. Change: longer keyframe baselines while the flight is slow
- `KF_PAR_SLOW` (rad): keyframe parallax threshold at full gate (0.06; base 0.03).
- `KFG_SLOW` (frames): keyframe gap limit while the gate is >= 0.5 (20; base `KF_MAXGAP` 10).
- Gate `slow_g`: 1 below `SLOW_V0`, 0 above `SLOW_V1` running RMS speed (v2_avg, tau 10 s), linear in between; it stays shut
  for the rest of the flight once the running RMS speed exceeded `SLOW_LATCH`, and for the first `SLOW_T0` frames.
  Used: `SLOW_V0=0.36 SLOW_V1=0.44 SLOW_LATCH=0.55` (v2_avg starts at 0.25 = 0.5 m/s, so the gate is shut at start-up; on slow
  flights it opens at ~3 s). Never opens on agile-hard/xfast, s3 warehouses / forests, train-hard; on normal-dev mean gate 0.76.
- Effect: window span on slow rooms 2.2 -> 3.0 s, big slow scenes 4.5 -> 8.4 s; fast flights unchanged. On 80 slow dev flights:
  scale 0.952 -> 0.960, low-excitation steps (|dv| < 0.05) ratio 0.934 -> 0.957 and sd log 0.41 -> 0.34.

Also added (default off; see section 4): `VPMIN_SLOW`, `SA_SLOW`, `DPF_SLOW`, `BFA_SLOW`, `SPX_SLOW` (same gate), host-only
`VINS_SLOWLOG=1` (prints running speed, gate, window span), and robust fusion in `make_ens.py` (`ENS_RT="ABS,K"` in the
environment: each frame a member farther than ABS m and K x the median member distance from the coordinate-wise median of the
members is left out of the average; unset = plain mean, generated code unchanged).

## 3. Results (`KF_PAR_SLOW=0.06 KFG_SLOW=20`, gate above)
Dev sets: dev 92 (s3 rooms / warehouses / forests, agile-hard/xfast, normal-dev), X 112 (normal-dev2 + realistic-camera rd-*),
Y 87 (train-hard/med/xfast, bias3-xfast/xxfast, hssd3); S 107 = the dev sets that contain slow flights (normal-dev, normal-dev2,
rd-*-Ldefault/Lnoisy/Lwindy/Lextreme, hssd3). E2 = a second, independently configured ensemble (members DPF_SIG 2.4 / KF_PAR
0.025 / OUT_PX 1.8 / VPRIOR_SIG 4 / PIPE_CAP 1.30e6, all with OUT_SCALE 1.01), paired against E2 without the flags.

| set | os101 | this | diff (se), better |
|---|---:|---:|---|
| dev 92 | 0.298 | 0.280 | -0.018 (0.007), 17/92 (only gated flights change; normal-dev 0.466 -> 0.391) |
| X 112 | 0.605 | 0.580 | -0.025 (0.017), 48/112 |
| Y 87 | 0.237 | 0.237 | -0.000 (0.001), 5/87 |
| pooled 291 | 0.398 | 0.383 | -0.016 (0.007), 70/291 |
| slow < 0.45 m/s (102) | 0.568 | 0.526 | **-0.042 (0.020), 58/102** |
| 0.45-0.7 m/s (64) / > 0.7 m/s (125) | 0.244 / 0.339 | 0.240 / 0.339 | -0.004 (0.003) / -0.000 (0.001), 2 of 125 fast flights changed |
| S 107 | 0.592 | 0.549 | -0.043 (0.018), 57/107 |
| S 107, E2 | 0.611 | 0.557 | **-0.054 (0.025), 54/107** (confirmation) |

Held-out flights (run once, never used for anything else):

| set | os101 | this | diff (se), better |
|---|---:|---:|---|
| test 208 (s3/s4 test, stage-2 test incl. the slow `heldout` set) | 0.286 | 0.282 | -0.004 (0.003), 13/208 changed |
| `heldout` (slow rooms, 16) | 0.500 | 0.450 | **-0.050 (0.034), 10/16** |
| other test sets (192, fast) | | | within +-0.002 (at most 1 flight per set changed) |
| realistic-camera test rt-* + EuRoC MH (65) | 1.002 | 0.950 | -0.052 (0.026), 17/65 changed |
| of these slow (39) | 1.164 | 1.082 | -0.081 (0.043), 21/39 |

On rt-* the big slow scenes gain most (forest / warehouse Ldefault and Lnoisy -0.24 .. -0.62), but the windy room flights
(rt-room-Lwindy, near-hover with gusts, 0.05-0.37 m/s) lose: 0.241 -> 0.508 (0/4 better; 164-0000 0.33 -> 0.76, 169-0000 0.19 ->
0.64). The dev windy flights (rd-*-Lwindy, 6) did not show this (room -0.06, forest -0.07, warehouse +0.01).

With robust fusion (`ENS_RT=2.0,5.0`, `vins_hi_e5_k_os101_slow_rt.wasm`): pooled 291 -0.018 (0.007); test 208 -0.004 (0.003),
`heldout` -0.055 (0.031); rt + EuRoC -0.054 (0.026). Alone on os101 it changes 9/291 dev flights (dev -0.001, X -0.001, Y -0.006:
one diverging member on a train-med flight), on E2 S -0.019 (one E2 blow-up removed). The looser `ENS_RT=1.0,4.0` hurts slow
rooms (normal-dev +0.012, 0/20 better: on slow flights members legitimately spread by more than 1 m).

Fuel (official sandbox, 6 fuelzips: gate never opens there): worst frame 6,296,978 (os101 6,296,693, +285), mean 5,295,834;
with `ENS_RT` 6,298,767 / 5,297,666. On slow flights (fuelprof replay = sandbox fuel, 6 slow feeds: normal-dev 2, normal-dev2,
heldout, big-scene Ldefault 2): worst frame 6,206,255 vs 6,206,023, p99.9 +0.2 %, mean +0.5 %. `viobench check` ok (both).
Sandbox ATE on the 6 fuelzips: 0.452 (= os101), with `ENS_RT` 0.446.

## 4. Other things tried (slow flights; S 107 or slow-68 = normal-dev + normal-dev2)
| change | result | verdict |
|---|---|---|
| `KF_PAR_SLOW` 0.045 / 0.06 / 0.09 (gate .40/.55 from start, slow-68) | -0.021 / -0.040 / -0.024 | lever found |
| same, gate open at start-up (v2_avg starts at 0.5 m/s) | agile / s3 flights changed (start hover dips) | gate shut at start + latch |
| `SLOW_T0=200` (gate shut for 10 s) | normal-dev2 gain -0.033 -> -0.010 | the first seconds matter |
| `KF_PAR_SLOW` 0.06 / 0.08 / 0.10 (S) | -0.013 / -0.019 / -0.015; E2 -0.043 / -0.016 | ~2 % alone |
| + `KFG_SLOW` 15 / 20 / 30 (S) | +0.003 (one member diverged) / -0.043 / -0.032; E2 -0.032 / -0.054 / -0.057 | 20 |
| `KF_PAR_SLOW 0.08 KFG_SLOW 20` | -0.036 (0.016); E2 -0.058 (0.024) | same as 0.06 |
| `KF_MAXGAP_SLOW 40` (existing hard switch) | slow-68 -0.010 | |
| `VPMIN_SLOW` 1.2 / 0.6, `SA_SLOW 0.7`, `BFA_SLOW 0.5` (slow-68) | +0.006 / -0.005 / -0.003 / +0.004 | no effect |
| `SPX_SLOW` 0.8 / pixel noise tighter (slow-68) | +0.059 (0.021) | no |
| `DPF_SLOW 0.7` (tighter depth prior), alone / with the window change (S) | +0.042 / +0.015; E2 +0.020 / +0.014 | rooms better, big scenes +0.4..1.1: no |
| `DPF_SLOW 1.4` (slow-68) | +0.024 | no |
| extra output scale on slow flights (offline) | best 1.015 x os101: -0.002 | no |

## 5. Excitation condition in the gate (`SLOW_EX`, `vins_hi_e5_k_os101_slowex.wasm`; not adopted)
Hypothesis: windy near-hover flights are slow but excited by gusts, so the longer window should not apply to them.
- `SLOW_EX` (m/s^2): the gate is also multiplied by a ramp that is 1 below `SLOW_EX` and 0 above `SLOW_EX1` (default 1.5x) of a
  running RMS (`SLOW_EXTAU` 5 s) of the change between successive 0.5-s means (`SLOW_EXBLK`) of the gravity-compensated acceleration
  that the IMU predicts for each new window frame (its dv from the newest frame). It starts at `SLOW_EXINIT` (default 2 x EX1), so
  the gate stays shut until low excitation has been seen. `VINS_SLOWLOG` prints it as the 7th column.
- Threshold fixed beforehand from non-windy dev flights (base member, t > 10 s): slow (n 96) p10/50/90 0.10/0.14/0.26; fast
  (n 102) p10 0.50, median 0.86; mid median 0.64 -> `SLOW_EX=0.25`, `SLOW_EX1=0.375`.
- Measurement refutes the hypothesis: windy flights are not more excited. This measure gives 0.088-0.158 for all 12 windy flights
  (dev and test), against 0.09-0.19 on normal slow flights. Raw IMU changes of block means at 0.03-0.5 s show the same: windy = normal
  slow at every scale (0.5 s: windy 0.12-0.14, normal 0.08, noisy-IMU slow flights 0.18, agile 0.33).
- Dev (vs os101): pooled 291 -0.016 (0.005), slow 102 -0.047 (0.014) 62/102, fast 0/125 and Y 0/87 changed; S -0.045 (0.013);
  E2 S -0.059 (0.023). Against the slow build: dev +0.004 (0.005), X -0.006 (0.012), S -0.002 (0.013), i.e. the same.
  dev windy (6): -0.100 (slow build -0.108).
- Held-out (once): rt-*-Lwindy 6 +0.012 (0.079) vs os101 (rooms 0.241 -> 0.337, 0/4; slow build 0.508), -0.171 / -0.200 vs the
  slow build on rooms / warehouses; but `heldout` (slow rooms) 0.500 -> 0.499 (slow build 0.450): the gain is gone. test 208
  -0.000 (0.002) vs os101, +0.004 (0.003) vs the slow build. In practice the condition only delays the gate by ~7-10 s at
  start-up (the RMS starts high), which also cost the slow gain with `SLOW_T0=200`; the windy differences look like chaos.
- Fuel (sandbox 6 fuelzips): worst 6,297,333, mean 5,296,091, ATE 0.452. `viobench check` ok.

## Build
```
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01"
X="-DKF_PAR_SLOW=0.06 -DKFG_SLOW=20 -DSLOW_V0=0.36 -DSLOW_V1=0.44 -DSLOW_LATCH=0.55"
./build_k.sh wasm vins_hi_e5_k_os101_slow "$S3 $O $X" "$S3 -DMAX_FEATS=40 $O $X" "$S3 -DSIG_PX=0.8 $O $X" "$S3 -DWIN=13 $O $X" "$S3 -DDPF_Z0=2.6 $O $X"
ENS_RT=2.0,5.0 ./build_k.sh wasm vins_hi_e5_k_os101_slow_rt ...   # same members, robust fusion
#   host twins: ./build_k.sh host NAME ... (/tmp/learned-<uid>/bin/host_vhiy_NAME); without $X and ENS_RT: = vins_hi_e5_k_os101
```

## Base: vins_hix
See `../vins_hix/README.md` (shared-error analysis, OUT_SCALE) and `../vins_hik/README.md` (members, caps, kernels).
