# vins_hibo: vins_hi_e5 with the Bayesian-optimised (vins_bo) flags in every member

Copy of `../vins_hi` (2026-12-03; sources unchanged, host binaries renamed `host_vhibo_NAME`, generated sources in
`/tmp/vhibo-<uid>-gen`). Exactly two variants were specified before testing (no further tuning):

- `vins_hi_e5_bo.wasm` (V1 "bo"): every member = s3 flags + `-DSIG_PX=0.45 -DHUBER=0.57 -DOUT_PX=1.8 -DSIG_ACC=0.18 -DSIG_GYR=0.068
  -DBIAS_FLOOR_G=0.0011 -DBIAS_FLOOR_A=0.0052 -DDPF_SIG=1.93 -DDPF_ADAPT=8` + the member's own change (base, MAX_FEATS 40,
  SIG_PX 0.8, WIN 13, DPF_Z0 2.6; the SIG_PX 0.8 member keeps 0.8).
- `vins_hi_e5_bopix.wasm` (V2 "bopix"): the same without `SIG_ACC` (stays at 0.28).

Build: `./build_bo.sh host|wasm e5|bo|bopix NAME` (`e5` reproduces vins_hi_e5: host replay diff 0.000, wasm code identical
after llvm-strip). Everything else (make_ens.py, build_ens.sh, ...) as in vins_hi, described below.

## Result (unaligned ATE, host replay, paired vs vins_hi_e5; * = flights the BO run used as its dev set)
| group | e5 | V1 bo | V2 bopix |
|---|---|---|---|
| s3 test 48 (rooms/warehouse/forest) | 0.264 | 0.242 (30/48 better) | 0.254 (25/48) |
| s3 dev* 40 + s4* 16 | 0.356 | 0.367 (28/56) | 0.376 (27/56) |
| stage-2 test 144 (agile rooms) | 0.261 | 0.263 (72/144) | 0.271 (78/144) |
| s3 test + s4 + stage-2 (208) | 0.286 | 0.286 (log ratio -0.019 +- 0.023) | 0.296 |
| EuRoC MH 9 | 0.237 | 0.207 (8/9) | 0.212 |
| realistic camera rt 56 | 1.185 | 1.201 (Lextreme flight 4.1 -> 11.2 m) | 1.163 |
| rt without Lextreme 50 | 1.149 | 0.985 | 1.109 |
| worst-frame fuel (sandbox, 6 fuelzips) | 7.79 M | 7.84 M | 7.88 M |
Verdict: no gain on the agile simulated flights (s3 test + s4 + stage-2) for either variant; keep vins_hi_e5. Details: SCENE_REALISM.md
("Ensemble with BO-tuned members").

---
# (inherited) vins_hi README
# vins_hi: ensembles of vins_fast for higher accuracy at more fuel

Copy of `../vins_fast` (solution.cpp, vmap.inc, hostsimd/, weights) taken on 2026-12-03. Its default build is unchanged: the host
binary built by `build_host.sh` with the s3 depth flags is byte-identical to the vins_fast one.

## Idea
vins_fast is chaotic: a tiny change (a scheduler cap, a noise setting) moves single flights by tens of centimetres, while the
mean over many flights stays the same. So configurations that are equally good on average make partly independent errors.
`vins_hi` runs K such configurations side by side in one solution and outputs their average (mean position, sign-aligned
normalized mean quaternion, mean twist). Fuel per frame is about K x 1.5 M.

## Files
- `solution.cpp`: vins_fast + flag `ENS_MEMBER` (member build: plain functions in a namespace, no exports) and
  `ENS_NO_MEM` (only the first member defines memset/memcpy/memmove). Without these flags nothing changes.
- `make_ens.py OUT.cpp "FLAGS m0" "FLAGS m1" ...`: writes one source that includes `solution.cpp` once per member, each in
  its own namespace with its own `#define`s (all of solution.cpp's macros are `#undef`'d between members, so members may
  differ in any compile-time setting), plus `init`/`step` that run every member and average them. A member that fails or
  outputs a non-finite value is dropped from the average.
- `build_ens.sh host|wasm NAME "FLAGS m0" ...`: host replay binary (`/tmp/learned-<uid>/bin/host_vhi_NAME`) or `NAME.wasm`.
- `build_list.sh host|wasm K NAME`: the first K members of the fixed member list (below).
- `build_host.sh`, `build_wasm.sh`: single model, as in vins_fast (host binary name `host_vhi_NAME`).

## Member list (order fixed before testing)
Every member: `-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2` + the x155 pipeline flags
of `build_host.sh`, plus: (1) nothing, (2) `MAX_FEATS=40`, (3) `SIG_PX=0.8`, (4) `WIN=13`, (5) `DPF_Z0=2.6`, (6) `DPF_SIG=2.4`,
(7) `PIPE_CAP=1.45e6`, (8) `KF_PAR=0.025`, (9) `OUT_PX=1.8`, (10) `PIPE_CAP=1.70e6`, (11) `PIPE_CAP=1.60e6`,
(12) `VPRIOR_SIG=4.0`, (13) `PIPE_CAP=1.50e6`, (14) `PIPE_CAP=1.40e6`, (15) `MAX_FEATS=28`, (16) `GRID_X=10 GRID_Y=7`.
Each member alone is within noise of member 1 on the development flights.

## Results (mean unaligned ATE, m; host replay = sandbox, checked on 3 flights)
Test flights were not used for any choice. "better" = flights where the ensemble beats member 1 alone.

| Build | Worst-frame fuel | Rooms/warehouses/forests, agile, blur + FoV (48) | Agile rooms (144) | Realistic camera, all speed tiers (56) | All test (248) |
|---|---:|---|---|---|---|
| vins_fast s3 (member 1 alone) | 1.72 M | 0.354 | 0.344 | 1.304 | 0.563 |
| `vins_hi_e3.wasm` (K 3) | 4.95 M | 0.292 (37/48) | 0.284 (116/144) | 1.240 | 0.502 (190/248) |
| `vins_hi_e5.wasm` (K 5) | 7.79 M | 0.264 (43/48) | 0.261 (120/144) | 1.185 | 0.470 (203/248) |
| `vins_hi_e10.wasm` (K 10) | 15.3 M | 0.255 (45/48) | 0.257 (123/144) | 1.200 | 0.470 (207/248) |
| K 16 | 23.9 M | 0.252 | 0.250 | 1.165 | 0.457 (210/248) |

Development flights (156, used for the choices): 0.602 -> K3 0.524, K5 0.498, K10 0.481, K16 0.476. Real EuRoC machine hall
(9 flights): 0.272 -> 0.237 (K5). Fuel: official sandbox, worst frame over 6 episodes (room, warehouse, forest); mean per
frame K3 3.9 M, K5 6.4 M, K10 12.9 M. Gains level off after about 5-7 members: what remains is error that all members share.

## Tried, not better
- Fusion rule: median, trimmed mean, distance-weighted mean: same as the plain mean.
- Members that differ only in the scheduler cap (chaos only): 8 members 0.510 vs 7 differently configured members 0.483 (dev).
- Expensive members (no pipeline, 3.9 M each; two Gauss-Newton iterations, 6.7 M each): ensembles not better than pipelined
  members at 1.5 M each.
- Cheap members (vins_mini settings, 0.55 M each): 3 of them 0.921 vs one vins_fast 0.602 (dev).
- Gyro-bias floor 0.5e-3 / 1e-3 / 4e-3 rad/s in all members: no gain.
