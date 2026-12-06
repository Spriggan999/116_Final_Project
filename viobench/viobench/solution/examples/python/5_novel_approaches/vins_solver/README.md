# vins_solver: alternatives to the dense Cholesky solve in vins_fast

Copy of `../vins_fast` (solution.cpp md5 278cb658, before the CHOL_SIMD work there) with new solver flags. All flags default
off; the default build is code-identical to vins_fast (wasm identical after stripping the name/producers sections, host binary
with the lf flags byte-identical to the vins_fast_s3_lf host twin).

## The system being solved
One Gauss-Newton step per cycle on the reduced (feature-Schur-complemented) normal equations: n = 8 shared states (gravity 2,
gyro/accel bias 6) + 9 per window frame (11 frames) = 107. Measured on 6 dumped flights (host flag `VINS_HDUMP=path`):
- frame-block pattern essentially dense: every frame block couples to the shared states and to nearly every other frame block
  (the marginalization prior is dense, feature tracks span the window); only oldest-newest blocks are 15-60 % zero;
  inside blocks about 38 % of the scalar entries are zero (velocity rows), which the existing skyline variant already exploits (-2 %);
- condition number 6e5 - 1.5e8, the same after Jacobi or 9x9-block scaling.

## Methods
| Method | Flag | Result |
|---|---|---|
| PCG, Jacobi or block-Jacobi preconditioner | (offline) | relative error (H-norm) still ~0.5 after 12 iterations: useless at this conditioning |
| Lagged / sliding factor (previous solve's matrix, window shifted by serial; removed frames deleted or Schur'd, new frames' rows current, optionally the newest 2-3 frames and the shared rows refreshed) as preconditioner | (offline) | remapped matrix is indefinite (eig(H^-1 M) from -1e4 to 5e3): off-diagonal frame blocks change 1-30 % per cycle (features gain observations or die, IMU factors composed on drops); PCG error 0.1-0.4 after 12 iterations. Incremental factor updates (methods 2, 3) have no usable factor to start from |
| Freeze the oldest K frames (smaller solve) | (removed) | 40 dev flights: +4.5 m (K 2), +9 m (K 4) |
| Row-oriented SIMD back substitution | `SOLVE_FAST=1` | solve kernel 150k -> 99k (same maths, other summation order); ATE identical to 3 decimals on 92 flights |
| Mixed precision: f32 factor + PCG in double | `CHOL_MP=1` (`MP_IT`, `MP_RL`, `MP_PIV`, `CU_MPS`, `CU_RL*`, `CU_MP*`) | below |

`CHOL_MP=1`: the lower triangle of H is converted to float (Cholesky is invariant to diagonal scaling, so no scaling); factored
right-looking in panels of 8 columns (`MP_RL=1`: diagonal block scalar, each later row's panel entries x = a Lpp^-T via lane
shuffles, then a rank-8 contiguous f32x4 row update from a transposed copy of the panel; pivots below `MP_PIV` x diag(H) are
raised, which keeps the preconditioner positive definite). The step is then `MP_IT` iterations of preconditioned conjugate
gradients in double from x = 0 (4-row f64 matvec with H, blocked f32 triangular solves). Offline the f32 factor never failed;
PCG errors (H-norm): 1 iteration median 1e-3 / max 0.16, 2 iterations 1e-5 / 2e-2, 3 iterations 2e-8 / 3e-3 (plain iterative
refinement diverges on the worst-conditioned systems). Scheduler units: panel diagonal block, then trailing rows in units of
about `CU_RLU` (25k); PCG start and each iteration are separate units.

Kernel fuel per solve at n = 107 (wasm fuel of each kernel run on dumped H matrices):

| | factor | step | total |
|---|---:|---:|---:|
| f64 dense Cholesky (CHOL8) + chol_solve | 930.6k | 150.5k | 1,081k |
| f64 + SOLVE_FAST | 930.6k | 98.8k | 1,029k |
| CHOL_MP, left-looking f32 (first version) | 658k + 15k setup | 438k (3 it) | 1,111k |
| CHOL_MP, MP_RL, MP_IT 3 | 520k + 46k setup | 325k | 891k |
| CHOL_MP, MP_RL, MP_IT 2 | 520k + 46k setup | 217k | 783k |

PCG iteration = f64 matvec 62k + f32 preconditioner 40k: the iterations cost a third of what the f32 factor saves.

## Whole model (official sandbox, 6 fuel zips, 7194 frames; host ATE paired against vins_fast_s3_lf)
| Build (vins_fast_s3_lf flags +) | Worst | p99.9 | Mean | dev 92 | test 64 |
|---|---:|---:|---:|---|---|
| (none) = vins_fast_s3_lf | 1,589,390 | 1,574,069 | 1,275,078 | ref 0.382 | ref 0.440 |
| SOLVE_FAST, CU_SOLVE 9.7 | 1,588,117 | 1,576,907 | 1,286,630 | -0.004 (se .019) | -0.005 (se .025) |
| CHOL_MP MP_IT 3 (mp3u) | 1,620,064 | 1,596,714 | 1,299,730 | -0.002 (se .021) | +0.008 (se .023) |
| mp3u + PIPE_CAP 1.47e6 (**vins_fast_s3_solver.wasm**) | 1,538,854 | 1,513,458 | 1,227,852 | -0.004 (se .020) | -0.004 (se .024) |
| mp3u + PIPE_CAP 1.45e6 | 1,513,932 | 1,493,598 | 1,215,747 | +0.044 (se .030) | - |
| mp3u + PIPE_CAP 1.40e6 | 1,456,633 | 1,435,313 | 1,165,393 | -0.002 (se .022) | +0.022 (se .022) |
| control: PIPE_CAP 1.47e6 only | 1,507,937 | 1,494,725 | 1,194,925 | +0.000 (se .020) | +0.012 (se .023) |
| control: PIPE_CAP 1.40e6 only | 1,439,817 | 1,418,743 | 1,139,778 | -0.012 (se .020) | +0.020 (se .024) |
dev = s3-dev, s3-warehouse-dev, s3-forest-dev, agile-hard-dev, agile-xfast-dev, normal-dev; test = s3-test, s3 warehouse/forest
test, s4-warehouse, s4-forest. MP_IT 2: dev +0.028 (se .026), 35/92 better (not used).

Why the worst frame does not move: with PIPE_SCHED the worst frame is set by PIPE_CAP (plus planning error), not by the chain
cost. A cheaper solve makes cycles shorter (mean fuel per frame goes up at the same cap); it lowers the worst frame only when
the cap is lowered with it, and on these flights lowering the cap alone (longer cycles) costs no measurable ATE down to 1.40e6.
The MP builds also sit ~20-30k above the cap-only builds at the same cap: the role constants of the planner (CU_PH0, CU_MID,
CU_PHL, fitted to the f64 chain) were not refitted.

## Build
`./build_wasm.sh OUT.wasm FLAGS` / `./build_host.sh NAME FLAGS` (-> /tmp/learned-<uid>/bin/host_vsol_NAME), as in vins_fast.
vins_fast_s3_solver.wasm = vins_fast_s3_lf flags +
`-DCHOL_MP=1 -DMP_IT=3 -DCU_MPS=3.83 -DCU_RLK=1.643 -DCU_RLR=274 -DCU_RLC=757 -DCU_SOLVE=1.1 -DCU_SOLC=12000 -DPIPE_CAP=1.47e6`.
