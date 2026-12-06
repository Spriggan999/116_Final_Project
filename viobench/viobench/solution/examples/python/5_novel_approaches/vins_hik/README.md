# vins_hik: vins_hi_e5 with the fast linear-algebra kernels (`vins_hi_e5_k.wasm`)

Copy of `../vins_hi` (scripts, weights, hostsimd/) with `solution.cpp` = `../vins_router/solution.cpp` (vins_fast + `ENS_MEMBER` /
`ENS_NO_MEM` + `PIPE_T0` / `PIPE_K0`) + the kernel patch of `../vins_fast` (`SKYLINE`, `SKY_ORDER`, `SKY_FAST`, `SKY_COST`, `IMU_FAST`,
`SCATTER_DIAG`, `FEAT_TRI`, `CHOL_SOLVE_FAST`; see "Faster linear algebra kernels" in `../vins_fast/README.md`). All new flags default
off: the five vins_hi_e5 members built from this source (`./build_list.sh host 5 NAME`) reproduce vins_hi_e5 exactly (host replay
diff 0.000 on 24 flights). `make_ens.py` additionally `#undef`s every flag a member names (e.g. `CU_FE_ON`) between members.
Host binaries are named `host_vhik_NAME`, generated sources go to `/tmp/vhik-<uid>-gen`.

## Members of vins_hi_e5_k
The five vins_hi_e5 members (s3 depth flags + base / `MAX_FEATS=40` / `SIG_PX=0.8` / `WIN=13` / `DPF_Z0=2.6`), each moved to the
refitted ("lf") cost model of vins_fast_s3_lf (as in `vins_router_flf`) with the start-up cap `PIPE_T0=60 PIPE_K0=0.9`, plus the
kernels with their cost constants (`CU_SKYB 6.2, CU_SOLVE 6.23, CU_SOLC 17980, CU_IMU 20500`, skyline constants = source defaults)
and a per-member `PIPE_CAP` chosen so that the member's planned scheduler cycles (VINS_PLOG, 15 fit feeds) match the same member
with the lf model at 1.55e6 without kernels:

| member | lf cycles @1.55M | kernel cap | k cycles | member worst frame lf -> k (15 fit feeds) |
|---|---:|---:|---:|---|
| base | 2.563 | 1.265e6 | 2.583 | 1,591k -> 1,350k |
| MAX_FEATS 40 | 2.841 | 1.275e6 | 2.863 (1.265e6) / 2.823 (1.285e6) | 1,614k -> 1,391k |
| SIG_PX 0.8 | 2.559 | 1.265e6 | 2.590 | 1,592k -> 1,362k |
| WIN 13 (n 125) | 3.231 | 1.235e6 | 3.262 (1.22e6) / 3.127 (1.265e6) | 1,615k -> 1,329k |
| DPF_Z0 2.6 | 2.563 | 1.265e6 | 2.580 | 1,598k -> 1,403k |

The kernel cost constants are per unit (multiply-add, row, row group, IMU factor) and needed no per-member refit: only the cap
differs. The cap-to-cycle relation is flat (+-0.01e6 moves cycles by ~0.03 frames), so these caps are not critical.

## Result (unaligned ATE, host replay, paired vs vins_hi_e5 = host_vhi_e5L)
| build | worst frame, sandbox 6 fuelzips | worst frame, 15 fit feeds (p99.9) | s3 + s4 (104) | stage-2 test (144) | all 248 |
|---|---:|---:|---|---|---|
| vins_hi_e5 (x155 members, cap 1.55M) | 7.79 M | 7.96 M (7.58) | 0.314 | 0.261 | 0.283 |
| lf members, cap 1.55M (= vins_router_flf) | 7.54 M | 7.64 M (7.44) | -0.012 (se 0.008) | +0.006 (0.008) | -0.001 (0.006) |
| cap-only control: lf members at the k caps, no kernels | 6.24 M | 6.43 M (6.21) | +0.020 (0.011) | +0.003 (0.008) | +0.010 (0.006) |
| **vins_hi_e5_k** (kernels + per-member caps) | **6.30 M (-19 %)** | 6.32 M (6.10) | **+0.003 (0.009)**, 49/104 better | **+0.002 (0.007)** | **+0.002 (0.005)** |

- The worst frame is set by PIPE_CAP, not by the kernels: the cap-only control reaches the same worst frame. What the kernels buy
  is unchanged cycle lengths at the lower cap (fresher estimates): k vs cap-only control -0.008 (se 0.006) on 248 flights,
  -0.018 (se 0.010) on s3 + s4; the control's own loss vs e5 (+0.010, se 0.006) is borderline. Mean fuel per frame:
  k 5.30 M, cap-only 5.46 M, e5 6.4 M.
- `viobench check` ok. Sandbox mean ATE on the 6 fuelzips 0.492 (cap-only 0.472; 6 flights, noise).

## Build
```
./build_k.sh wasm vins_hi_e5_k "$S3" "$S3 -DMAX_FEATS=40" "$S3 -DSIG_PX=0.8" "$S3 -DWIN=13" "$S3 -DDPF_Z0=2.6"
#   S3="-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2"; host twin: ./build_k.sh host NAME ...
./build_k.sh host|wasm NAME --family c|lf|x155 ...   # cap-only control / lf at 1.55M / plain vins_hi members
```

## Other member sets (e.g. the BO-tuned vins_hibo members)
`build_k.sh` takes any member list (member flags without pipeline / cost-model settings) and adds the lf model, the start-up cap,
the kernels and the member's cap (from WIN / MAX_FEATS; a member's own `-DPIPE_CAP` wins). Noise / prior flags do not change the
costs, so the caps carry over: `./fit_cap.sh bobase "$S3 $BO"` gives 1.269e6 for the vins_hibo V1 base member (plain base member:
1.274e6 by the same interpolation; built with 1.265e6). For vins_hibo V1:
```
BO="-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_ACC=0.18 -DSIG_GYR=0.068 -DBIAS_FLOOR_G=0.0011 -DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8"
./build_k.sh wasm vins_hi_e5_bo_k "$S3 $BO" "$S3 $BO -DMAX_FEATS=40" "$S3 $BO -DSIG_PX=0.8" "$S3 $BO -DWIN=13" "$S3 $BO -DDPF_Z0=2.6"
```
A member with another WIN or MAX_FEATS (or other cost-relevant flags: GRID_X/Y, PIPE_MAX, EDGE...) needs `./fit_cap.sh TAG
"FLAGS" [caps]` first (about 15 s) and its cap passed as `-DPIPE_CAP=...` in its flags.
