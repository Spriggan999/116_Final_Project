# vins_hix: the error shared by the vins_hi_e5_k members, and a scale debias (`vins_hi_e5_k_os101.wasm`)

Copy of `../vins_hik` (same scripts; host binaries are named `host_vhix_NAME`, generated sources go to `/tmp/vhix-<uid>-gen`).
New flags in `solution.cpp`, all default off. The default build is code-identical to `../vins_hik/vins_hi_e5_k.wasm`
(llvm-strip md5 83899c41...), and its host twin reproduces `host_vhik_vfy_e5k` exactly (diff 0.000 on 92 flights).

Question: ensembles of vins_fast members saturate (K5 = K10 on the test flights), so what is left is error that all members
share. What is it, and can a cheap change to every member remove part of it? All numbers are mean unaligned ATE (m),
host replay, paired per flight against vins_hi_e5_k.

## 1. Error decomposition (dev, 92 flights: s3-dev 24, s3-warehouse-dev 8, s3-forest-dev 8, agile-hard/xfast-dev 32, normal-dev 20)
ATE after removing one error component at a time (per-flight optimal alignment, rotations about the c0 origin):

| group | unaligned | scale only | yaw only | yaw + tilt | rot + scale | SE(3) | Sim(3) | linear drift (velocity bias) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s3-dev rooms | 0.185 | 0.173 | 0.169 | 0.160 | 0.147 | 0.111 | 0.106 | 0.106 |
| s3-warehouse-dev | 0.315 | 0.269 | 0.291 | 0.256 | 0.203 | 0.191 | 0.179 | 0.207 |
| s3-forest-dev | 0.416 | 0.373 | 0.377 | 0.350 | 0.299 | 0.259 | 0.228 | 0.221 |
| agile-hard-dev | 0.306 | 0.263 | 0.298 | 0.287 | 0.242 | 0.211 | 0.203 | 0.172 |
| agile-xfast-dev | 0.212 | 0.206 | 0.202 | 0.186 | 0.180 | 0.121 | 0.118 | 0.129 |
| normal-dev (slow) | 0.470 | 0.400 | 0.451 | 0.435 | 0.357 | 0.286 | 0.259 | 0.249 |
| **all 92** | **0.304** | 0.270 (-11 %) | 0.287 (-6 %) | 0.271 (-11 %) | 0.233 | 0.188 (-38 %) | 0.175 | 0.171 (-44 %) |

Other checks (all 92):
- Start-up: replacing the first 1 / 2 / 5 s by the truth (rest shifted, or shifted and re-oriented) does not lower the ATE
  (0.316 / 0.309 / 0.307). Early output errors are transients that later solves correct; they are not carried forward.
- Heading / tilt from the output attitude: rotating every estimated displacement by the attitude error of its frame removes
  only 3 % (0.294; yaw part alone 0.295). Attitude yaw error grows 0.8 deg (5 s) -> 2.3 deg (60 s); tilt error ~0.5 deg and
  not systematic in direction (mean body pitch +0.16 deg at 5 s, +0.06 deg later, se 0.03-0.05).
- Velocity bias: the fitted linear drift has no common direction (mean over flights ~0 in forward / lateral / vertical);
  removing it per flight explains 44 %, close to what a linear fit removes from a Brownian random walk (~55 %).
- Speed: replacing the length of each 1-s step by the true length (keeping the estimated direction) halves the slow
  flights' error (normal-dev 0.470 -> 0.232) but does not help the s3 rooms.
- Output jitter (< 1 s) is only 0.019 m RMS: output smoothing cannot help.
- **Scale shrink:** estimated displacements are systematically short. Regression slope est/true of displacements over
  0.5 / 2 / 10 / 30 s windows: 0.977 / 0.978 / 0.978 / 0.979 (normal-dev 0.93-0.95, rooms 0.99), the same for the single
  base member (0.979), so it is shared. Single-member builds isolate the cause: the zero-mean velocity prior.
  | single member, ratio at 0.5 s / 30 s | base | VP_MIN 0.4, VP_K 0.6 | VP_MIN 1.6, VP_K 2.4 | no velocity prior | DPF_SIG 3.0 | no depth prior | no ZV | SIG_ACC 0.14 |
  |---|---|---|---|---|---|---|---|---|
  | ratio | 0.979 / 0.980 | 0.940 / 0.942 | 0.989 / 0.983 | 0.996 / 0.963 | 0.978 / 0.983 | 0.960 / 0.920 | 0.977 / 0.975 | 0.985 / 0.997 |

**Reading.** The shared error is mostly random-walk drift of position (and some heading), driven by the noise all members see;
there is no large deterministic bias. The only systematic component is a ~2 % scale shrink from the velocity prior. The
relocalization map is worth ~8 % (all members `MAP=0`: +0.024, se 0.007).

## 2. Fixes tried (every member; dev 92 = above, X = normal-dev2 + realistic-camera rd-* 112 flights, Y = train-hard/med/xfast,
bias3-xfast/xxfast, hssd3 87 flights; diff = this - vins_hi_e5_k, se, flights better)

| change (flag) | dev 92 | X 112 | Y 87 | verdict |
|---|---|---|---|---|
| prior centred on 75 % of the IMU-predicted velocity (`VP_CTR=75`) | -0.030 (.015) 53/92 | **+0.163 (.071)**: blow-ups (0.39 -> 4.1 m) | | no: loses the prior's restoring force |
| same, 50 / 90 % | -0.021 / +0.004 | +0.051 / +0.192 | | no |
| `VP_CTR=75` + spike guard (`VP_CG=1.5`: no centring if predicted speed > 1.5 x running RMS speed) | -0.019 (.013) 50/92 | -0.016 (.019) 60/112 | -0.026 (.032) 42/87 | not clear: pooled -0.020 (.013); in a second, independent ensemble -0.005 (.009), dev +0.012 |
| guard variants `VP_CG=2.0` / `VP_CTR=50` | -0.015 / -0.014 | +0.002 / +0.017 | -0.014 / -0.026 | pooled -0.008 / -0.006 (se .011-.012) |
| velocity prior not folded into the marginalization prior (`VP_MARGF=0`) | -0.010 (.010) | +0.034 (.030), blow-ups | | no |
| light-tailed velocity prior (`VP_Q4=25`) | +0.009 (.014), warehouses +0.156 | +0.005 (.017) | | no |
| weaker / stronger quadratic prior (`VP_MIN 1.6 VP_K 2.4` / `0.4 0.6`) | -0.001 / +0.067 | +0.020 | | no |
| map noise `MAP_SIG_PX` 1.0 (0.7 / 1.4 / 3.0) | -0.016 (.008) (-0.004 / -0.009 / -0.002) | +0.003 (.005) | +0.005 (.005) | no (dev gain does not repeat) |
| `MAP_ZMAX=20`, `ZV_PX=0`, `DPF_SIG` 1.4 / 3.0 | +0.006 / -0.011 / +0.008 / +0.026 | | | no |
| **output scale x1.01 (`OUT_SCALE=1.01`)** | **-0.006 (.002) 56/92** | **-0.011 (.002) 73/112** | +0.003 (.001) 33/87 | **yes** (small) |

Output scale grid on dev (offline): 1.000 0.304, 1.005 0.300, 1.010 0.298, 1.015 0.299, 1.020 0.302. The ATE-optimal
factor (1.01) is below the 2 % shrink because scaling up also scales the drift. In a second, independently configured
ensemble (members DPF_SIG 2.4 / KF_PAR 0.025 / OUT_PX 1.8 / VPRIOR_SIG 4 / PIPE_CAP 1.30e6) `OUT_SCALE=1.01` gives the same
pattern: dev -0.004, X -0.010, Y +0.002, pooled -0.0047 (se 0.0013), 166/291 better.

## 3. Held-out flights (run once) and fuel: `vins_hi_e5_k_os101.wasm`
| set | vins_hi_e5_k | OUT_SCALE 1.01 | diff (se), better |
|---|---:|---:|---|
| s3-test rooms 32 | 0.204 | 0.203 | -0.000 (.002) 17/32 |
| s3-warehouse-test 8 / s3-forest-test 8 | 0.446 / 0.418 | 0.422 / 0.401 | -0.024 (.006) 8/8 / -0.017 (.011) 5/8 |
| s4-warehouse 8 / s4-forest 8 | 0.460 / 0.689 | 0.445 / 0.660 | -0.016 (.010) 5/8 / -0.029 (.008) 8/8 |
| stage-2 test 144 (agile, fresh, heldout, test2) | | | -0.001 to -0.008 per set |
| **all 208** | **0.291** | **0.286** | **-0.005 (se 0.001), 131/208** |

Official sandbox, 6 fuel episodes: worst frame 6,296,693 (vins_hi_e5_k 6,296,568: +125), mean 5,295,585; the estimator is
untouched, only the output is scaled. Sandbox ATE on the same 6 episodes 0.452 (vins_hi_e5_k 0.492, 6/6 better).
`viobench check` ok.

## Build
```
S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; O="-DOUT_SCALE=1.01"
./build_k.sh wasm vins_hi_e5_k_os101 "$S3 $O" "$S3 -DMAX_FEATS=40 $O" "$S3 -DSIG_PX=0.8 $O" "$S3 -DWIN=13 $O" "$S3 -DDPF_Z0=2.6 $O"
#   without $O: vins_hi_e5_k (code-identical); host twin: ./build_k.sh host NAME ...
```

## New flags (solution.cpp, default off)
- `OUT_SCALE` (float): output positions in c0 and the output velocity are multiplied by it.
- `VP_CTR` (int, %): the velocity prior of a new frame is centred on VP_CTR % of its IMU-predicted velocity instead of zero.
  `VP_CG` (float, with VP_CTR): no centring when the predicted speed exceeds VP_CG x the running RMS speed.
- `VP_MARGF` (int, %): share of the velocity prior folded into the marginalization prior.
- `VP_Q4` (int, %) / `VP_Q4MAX`: velocity prior weight |v|^2 / vsig^2 clamped to [VP_Q4 %, VP_Q4MAX] (IRLS, light tails).

## Base: vins_hik
See `../vins_hik/README.md` (members, per-member PIPE_CAP, kernels, fit_cap.sh).
