# vins_gated: rig-gated VINS ensembles

9-member ensembles of the `vins_final` estimator. The ensemble reads `T_cam_imu` in `init`:
- translation == 0 (ideal simulated rig): members 0-4 run;
- translation != 0 (calibrated real rig): members 5-8 run.

Members that are not active are never initialised or stepped, so they cost no fuel. The active members are averaged at the output.
The real side is always the four e4x0+k1 (vins+7) members, so real-episode outputs are bit-identical to vins+7.

| wasm | sim side (5 members) | sandbox max fuel (local) |
|---|---|---|
| `vins_gated_gG1R2.wasm` | G1: base, mf40, spx, w13, z26, each with +16 feature tracks and k1 | 6.54M |
| `vins_gated_gF2.wasm` | vins+5 members exactly | 6.13M |
| `vins_gated_g3rd.wasm` | mix x10111 (mf40 at 40 tracks, the others +16), k1 | 6.31M |
| `vins_gated_g4th.wasm` | mix x10101 (mf40 and w13 without extra tracks), k1 | 6.33M |

Changes from `vins_final`:
- `solution.cpp`: `DKF` ("k1"). The adaptive depth-prior centre becomes a scalar Kalman state instead of a fixed-gain average.
- `make_ens.py`: `ENS_GATE` (per member `b`/`s`/`r`) and optional `ENS_TRIM` (trimmed mean; not used here).
- `build_ens.sh`: `OPT`, `XFL` and `ENS_MEM` hooks. All four builds use `-mllvm -inline-threshold=5000`.
  This lowers max fuel by about 2% with bit-identical outputs.

## Build

```
bash build_gated.sh all   # or gG1R2 | gF2 | g3rd | g4th
```

Needs the wasi-sdk toolchain under `viobench/solution/build/toolchain`. The output names are the internal build names
(`gG1Ri5`, `gFi5`, `g3rd`, `g4th`). These reproduce the committed wasms byte for byte.
