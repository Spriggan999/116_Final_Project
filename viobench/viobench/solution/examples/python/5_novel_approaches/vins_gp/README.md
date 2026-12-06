# vins_gp: vins_fast with a Gaussian-process spatial depth prior (experiment)

Copy of `../vins_fast` (same estimator, same build scripts). The GP prior sits behind `-DGP_DPF=1`; with it off, the code
gives the same results as vins_fast (0.000 difference on 120 flights).

## Idea
vins_fast puts the same log-depth prior on every new feature: ln z ~ N(mu, DPF_SIG^2), where mu follows the depth of
well-triangulated features (`DPF_ADAPT`). In large scenes the depth changes a lot across the image (near floor, far walls
or trees), so a single centre fits poorly. With `GP_DPF=1`, a new feature's prior centre (and optionally its sigma) is
the posterior of a GP over bearing directions:
- Training points: up to `GP_N`=32 window features with a triangulation angle >= `GP_PAR` (rad, first vs last
  observation). Each point's position is expressed in the newest camera: unit bearing b and target ln z. Noise sd is
  `GP_N0` + `GP_SANG` / angle.
- Kernel: `GP_S`^2 exp(-|b-b'|^2 / 2 `GP_L`^2). The optional `GP_ELEV` term adds the elevation relative to gravity.
- Mean function: the adapted global centre. `GP_MEAN=1` uses the weighted mean of the points instead. `GP_TGT=1` fits
  the GP on inverse depth.
- Each frame that allocates features gets one 32x32 Cholesky refit (`GP_REFIT`). Prediction happens at the new
  feature's bearing in the newest camera, which is its anchor.
- Prior sigma = `GP_SK` (sd + `GP_NUG`), clamped to [`GP_SMIN`, `DPF_SIG`]. `GP_SMIN` = `DPF_SIG` means the GP moves
  only the centre. The centre follows the point when the feature is re-anchored.
- Other flags: `GP_ZON` (m) uses the GP only while the global centre is beyond this depth. `GP_INIT_ONLY` uses the GP
  only for the start depth of features that fail triangulation. `GP_SHADOW` (host only) computes and logs the GP
  without using it (`VINS_GPLOG`, `VINS_DLOG` "G" lines).

## Results (host replay, unaligned ATE, paired against vins_fast_s3)
Open-loop check (shadow mode, depth from triangulation with ground-truth poses, 28k features): the GP centre predicts
ln depth better than the global centre: RMSE 0.44 vs 0.59 (rooms 0.38 / 0.53, warehouses 0.49 / 0.66, forests
0.55 / 0.71). It is better in every parallax bin.

Closed loop, 120 selection flights (stage-3-like dev sets, s4 large scenes, realistic-camera dev). Standard error is
about 0.025.

| Variant | rooms 48 | warehouses 32 | forests 40 | all 120 |
|---|---|---|---|---|
| GP sigma used (GP_SMIN 0.3) | | | | about +0.05 (40 flights) |
| GP_SMIN 1.5 | +0.33 (one blow-up) | -0.02 | +0.07 | +0.15 |
| GP_SMIN 1.75 | -0.03 | +0.02 | +0.03 | +0.00 |
| **centre only (GP_SMIN 2.0)** | -0.02 | +0.00 | +0.01 | **-0.003** |
| centre only, GP_PAR 0.02 | +0.08 | -0.04 | -0.04 | +0.01 |
| init only | -0.02 | +0.12 | +0.02 | +0.03 |
| scene-gated (GP_ZON 3-5 m) | -0.01..+0.02 | +0.02..+0.07 | +0.04..+0.09 | +0.02..+0.05 |

Tested and also neutral or worse: GP_L 0.2 / 0.6, elevation kernel, inverse-depth GP, data-mean function, no
edgelets, GP_S 0.4 / 1.0.

Test (257 flights, run once): centre only -0.002 (se 0.017). GP_PAR 0.02 gave +0.018: better in large scenes, worse on
rooms and slow flights.

## Fuel (official sandbox, 6 local fuel episodes)
`vins_gp_s3.wasm` worst frame 1.859M vs 1.718M (+8%), mean 1.320M vs 1.283M (+3%). The GP fit is not in the
scheduler's cost model (`CU_*`).

## Verdict
The GP is a better depth predictor, but it does not improve the trajectory. A tight GP sigma makes results worse. It
counts the window's own measurements twice, because the prior is built from features that are already in the cost.
Moving only the centre is neutral. Not adopted.

Build: `./build_wasm.sh OUT -DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2 -DGP_DPF=1 -DGP_SMIN=2.0`.
Host: `./build_host.sh NAME <same flags>` writes /tmp/learned-<uid>/bin/host_vgp_NAME.
