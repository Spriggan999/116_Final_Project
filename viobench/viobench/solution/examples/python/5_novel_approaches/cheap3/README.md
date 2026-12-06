# cheap3: the lean IMU-only heading follower at about 60 fuel per frame

A copy of `../cheap` (same flags and defaults; see `../cheap/README.md` for the model) with one new step, `-DLEAN3=1`.
It runs the lean rule model (`cheap2_lean`: yaw from the camera-y gyro, yaw-limit-cluster bias, rule speed, leash)
at 59-61 fuel in the worst frame instead of 178, at about the same accuracy.

## Where the 178 went (`-DLEAN=1 -DNS=10 -DLSIG=0`)

Every frame did all of it: output stores 27, gyro-z sum over 10 rows 33, heading rotation (SIMD) ~25, |yaw| average
~10, cluster test and bias update ~35, position step ~25, guards and loads/stores of the state in linear memory.
The constant-position model costs 24, almost all of it the 13 output values (7 SIMD stores), which every frame must
write: the runner fills the output with NaN before each step, so nothing written in an earlier frame survives.

## What LEAN3 does

- **Per frame** (the floor, ~30 fuel): 7 output stores of cached values (x via a lane replace, z as one f64 store),
  a few gyro-z rows added to a running total, a `br_table` on the phase, the next phase.
- **Per group of 8 frames (0.4 s)**: the model runs once on the group's gyro sum. Its update is cut into slices that
  run one per frame during the next group, in dependency order: group sum + guard, cluster residual, |yaw| average +
  speed, bias gain, bias + heading increment, heading rotation, x, z.
- **Row balancing**: the number of gyro rows read differs per phase (`sched.h`, made by `gen.py`): heavy slices read
  0-1 rows, light ones 3-6. All rows of a group count equally. 19-22 rows per group are as good as 80 on the
  selection sets (with 8 rows per group it gets worse).
- **Model details that matter at 0.4 s groups**:
  - the bias is updated before the heading uses the group's rate (the other order cost about 6 %);
  - a group counts as a yaw-limit hit only when the |yaw| average shows a turn under way (`EG` = 0.58). Groups at the
    start of a turn mix the overshoot into the mean and would pull the bias;
  - the flights start with a yaw-limit turn a few frames in, so where the groups start (`L3PH0`) matters by +-2 %.
    It was chosen on the selection sets;
  - the output is predicted `XL` = 1.44 groups ahead, which makes up for the pipeline delay of 8-15 frames.
- State lives in scalar wasm globals (`__attribute__((address_space(1)))`, one instruction per access). Two clang
  issues: v128 wasm globals crash the object writer, and a constant stored into an f64 global is emitted as `i64.const`
  (invalid module). Hence scalar globals and `opq()` in `l3_init`. `memory.copy` costs one fuel per byte, so it does not
  help with the output.
- Any camera mount other than camera y = +-IMU z runs a plain per-frame step (`l3_generic`, not fuel-optimised).

## Builds

| build | flags | worst frame | mean |
|---|---|---|---|
| cheap3_lean | `-DLEAN3=1` (schedule 1: `fin:4 r:5 ev:3 kc:1 b+urot:2 head:1 x:3 z:3`, `L3PH0=3`) | 61 | 59 |
| cheap3_lean59 | `-DLEAN3=1 -DL3S=2 -DCP0=1e-9 -DL3PH0=4` (branch-free hit mask; `fin:3 r+m:0 ev:3 bm:1 urot:6 head:0 x:3 z:3`) | 59 | 58 |
| cheap3_lean_ts | `-DLEAN3=1 -DL3S=3 -DL3TS=1 -DL3TSN=4 -DTSEMA=20 -DTSLP=2.0 -DTSHP=20.0 -DTSC=0.10` (thrust-spread speed scale, see below) | 61 | 59 |

```bash
./build_wasm.sh OUT.wasm -DLEAN3=1            # wasi-sdk, -O3 -msimd128
./build_host.sh NAME -DLEAN3=1                # host replay twin /tmp/learned-<uid>/bin/host_cheap_NAME
python3 gen.py "fin:4 r:5 ev:3 kc:1 b+urot:2 head:1 x:3 z:3" "..." "..." > sched.h   # schedules 1, 2, 3
```

`gen.py` phases are `slice+slice:G[:A]` (G gyro-z rows, A accelerometer-z rows). A schedule can span several groups
of 8 (schedule 3 is 32 phases = 4 groups); every group must read the same number of rows.

## Thrust-spread speed scale (`L3TS=1`, schedule 3)

The rule speed is one value for every scene, but larger scenes are flown faster, and there the thrust changes more.
Schedule 3 reads one accelerometer-z row per group and, once per 4 groups (1.6 s), updates
`q = sqrt(EMA_20s(|LP_2s(thrust) - LP_20s(thrust)|) / TSC)`, clipped to [0.6, 1.8], in four slices (`ts1..ts4`, one per
group, each in the x phase of its group). The speed is multiplied by `q`. To fit the slices, that schedule reads 17
gyro rows per group instead of 22 (this alone: +0.4 % on the selection sets). The first update is primed so that it
does not see a partial sum (`L3ACNT`, `L3TS1PH` from `gen.py`); without that the start transient ruined whole flights.


## Results (host replay, mean unaligned ATE in m; reference = the cheap2_lean twin, `-DLEAN=1 -DNS=10 -DLSIG=0`)

| flights | cheap2_lean | cheap3_lean | cheap3_lean59 | cheap3_lean_ts |
|---|---|---|---|---|
| s3 dev (40, selection) | 3.695 | 3.572 | 3.609 | 3.381 |
| agile/normal dev (52, selection) | 3.459 | 3.455 | 3.496 | see below |
| s3 test (48) | 2.867 | 2.886 | 2.933 | 2.898 |
| s3 test weighted (0.5 rooms / 0.25 / 0.25) | 3.203 | 3.200 | 3.243 | 3.199 |
| s4 big scenes (16) | 5.045 | 5.035 | 4.954 | 5.041 |
| stage-2 test (144) | 2.399 | 2.409 | 2.433 | 2.375 |
| L-levels (96) | 6.336 | 6.362 | 6.347 | 6.755 |

Thrust scale on the selection sets (alignments 3 and 5 averaged; cheap3_lean twin first): s3 weighted 3.875 -> 3.656,
agile dev 2.379 -> 2.439, normal dev 5.245 -> 4.875. On the report sets it does not carry over as a clear gain: s3 test
rooms +1.7 %, warehouses -3 %, forests +1 %, stage-2 -1.4 %, held-out -7 %, and the L-levels +6 % (noisy, windy and
extreme levels read a larger thrust spread and fly the estimate too fast). It is kept as an option, not as the default.

Averaged over all 8 group alignments, both builds are within 1 % of cheap2_lean on the selection sets (alignment
spread about +-2 %). Group lengths of 10 and 12 frames would save 3-6 more fuel, but lost 1-2 % on the agile dev sets.

## Tried, not adopted

- Bulk-memory output copy (`memory.copy` is charged per byte); v128 wasm globals (compiler crash).
- Groups of 12-16 frames; sat (bias) on 4-frame windows (as accurate, but costs ~6 fuel per frame more).
- Prior count on the bias mean (`CP0` = 2-8) and a narrower capture window (`SDELTA` = 0.04): not better than the
  turn gate.
- 1-2 gyro rows per frame on average: s3 dev 1.7-4 % worse.
- Thrust scale variants on the selection sets: TSC 0.09 / 0.11 (trade s3 against agile rooms), one-sided scale
  (`TSLO=1`, only faster: worse than two-sided at every TSC), narrower clips (0.7-1.4, 0.8-1.25: no change; the scale
  rarely leaves that range). Free rule parameters (S0, W0, TW, LAM, XL, EG): big scenes want faster, agile rooms slower,
  so a single value cannot help both.
