# cheap: IMU-only heading follower (180 to 13k fuel per frame)

A very cheap estimator for agile flights that start without a hover. It never looks at the image.

## How it works (`solution.cpp`)

- **Heading**: integrate only the camera-y gyro rate (yaw, since camera 0 is level and the drone stays close to
  level) into a unit vector. The update is a second-order rotation, so there are no trig calls.
- **Yaw-gyro bias**: when the drone turns in place it turns at its yaw-rate limit, about 40 % of the frames.
  The per-frame yaw reading then falls into two sharp clusters at `bias + WP` and `bias - WN`
  (WP = 0.639, WN = 0.657 rad/s, measured on simulated flights). Readings near a cluster update a robust running
  mean of the bias. Readings far from both clusters change nothing, so a different limit only turns the correction
  off. After ~30 s the bias error is ~0.004 rad/s RMS; without the correction it is ~0.03.
- **Speed**: the autopilot slows down while it turns, so forward speed = `S0 * max(0, 1 - e/W0)`, where `e` is
  a 0.25 s average of |yaw rate|. That speed is also multiplied by `exp(-(SIG t)^2/2)` because the heading
  uncertainty grows over time.
- **Position**: move along the horizontal nose direction. A weak leash (`LAM`) pulls toward a fixed point
  (`CX, CY, CZ`), which keeps the estimate from running away.
- **Gate** (`-DGATE=1`, the "safe" build): the speed model only fits an agile autopilot. Two running checks scale
  the speed down to 0 when the flight does not look like one (slow cruise, wind stall, very noisy IMU):
  - the fraction of frames inside the yaw-limit clusters;
  - the spread of the low-passed thrust magnitude.
- **Learned speed** (`-DGP=1`): the yaw-rate rule is replaced by a kernel regression of forward speed. It uses
  128 random Fourier features, which approximate a Gaussian-process / kernel-ridge regressor. The 43 inputs are
  pair means of the camera gyro rates (yaw bias removed) and of |specific force| - g over the last 20 frames, plus
  three |yaw rate| averages. The weights are in `gp_weights.h` (input scaling is folded in). It was trained offline
  on simulated agile flights and selected on dev flights. `-DGP_HEADER='"gp_weights_p4.h"'` uses 4-frame groups
  (23 inputs), which is cheaper. To regenerate a header, use `gen_header.py MODEL.npz OUT.h PAIR` (kept with the
  training scripts outside the repo).

- **Thrust-spread speed scale** (`-DTSCALE=1`): speed is multiplied by sqrt(spread / reference), clipped to [0.6, 1.8].
  The spread is that of the band-passed thrust (low-passed |specific force| minus its slow mean). Flights in big
  scenes change thrust more and fly faster than the rule assumes.
- **GP context inputs** (`-DGP=1 -DGPCTX=1`, header with 45 inputs): two extra inputs, the running mean |yaw rate|
  and the running thrust spread, so the regressor can see how the flight as a whole behaves.
- **Lean step** (`-DLEAN=1`): the same rule model, written for the lowest worst-frame fuel:
  - only the gyro-z column is summed (camera y is IMU z);
  - one running yaw-bias estimate serves both clusters;
  - no time shrink (`-DLSIG=0`), and y is held constant;
  - heading (sin, cos) and position (x, z) are updated as 2-lane SIMD pairs;
  - min/max use single wasm instructions.

  With `-DTSCALE=1` the thrust spread is an EMA (`TSEMA` s) of |band-passed thrust| from `NA` accelerometer-z rows.
  `-DLSPLIT=4` runs the bias update, the two thrust updates and the position step (4 x DT) on alternating frames,
  so the thrust scale adds almost no worst-frame fuel.

Rotation is reported as identity and the twist as zero, since only position is scored. All flags are `-D` macros at
the top of `solution.cpp`. `-DSAT=0 -DW0=0.8 -DSIG=0.02` gives the first version, which had no bias correction.

## Build / evaluate

```bash
./build_wasm.sh OUT.wasm [-DGATE=1] [-DGP=1] # wasi-sdk, -O3 -msimd128, no bulk memory
./build_host.sh NAME [-D...]                 # host replay twin /tmp/learned-<uid>/bin/host_cheap_NAME
python3 ../hosttools/hosteval.py /tmp/learned-$(id -u)/bin/host_cheap_NAME --ref ... --sets ...
python ../msckf/sandbox_eval.py OUT.wasm EP.zip ...   # fuel
```

`-DS0=0 -DLAM=20 -DSAT=0` builds a constant-position reference that runs on the host.

Round-2 builds:

| build | flags |
|---|---|
| cheap2_lean | `-DLEAN=1 -DNS=10 -DLSIG=0` |
| cheap2_lean_ts | lean + `-DTSCALE=1 -DTSEMA=20 -DTSLP=2.0 -DTSHP=20.0 -DTSC=0.09 -DNA=2 -DLSPLIT=4` |
| cheap2_lean_ts03 | lean + `-DTSCALE=1 -DTSEMA=20 -DTSC=0.16 -DNA=6 -DLSPLIT=4` (0.3 s / 5 s thrust band) |
| cheap2_gpc | `-DGP=1 -DGPCTX=1 -DGP_HEADER='"gpc.h"'` (header generated outside the repo, 45 inputs) |

## Results (unaligned ATE in m, mean over flights; host replay, which matches the sandbox)

| flights | constant position | cheap | cheap GATE=1 | cheap GP=1 | cheap GP=1 GATE=1 |
|---|---|---|---|---|---|
| agile, blurred, FoV 75-135, rooms (56) | 2.51 | 2.28 | 2.27 | 2.15 | 2.17 |
| agile, warehouses (16) | 10.01 | 5.71 | 6.16 | 5.42 | 5.89 |
| agile, forests (16) | 5.92 | 4.10 | 4.20 | 3.89 | 4.07 |
| slow / windy / noisy-IMU levels (52) | 3.35 | 8.25 | 3.56 | 6.21 | 3.44 |
| worst frame (fuel, sandbox) | 24 | 342 | 541 | 179 | 182 |

Every frame costs the same. The 4-frame-group GP build takes 8,516 fuel and scores 3.135 m mean over the 88 agile
flights (GP=1: 3.063, cheap: 3.236, constant: 4.491).

Round 2, host replay (unaligned ATE in m, mean over flights). s4 = server-like flights in large warehouses and
forests. Stage-2 test = agile-*-test, fresh-*, heldout, test2-* (144 flights). L-levels = rd-/rt- level sets (96).

| flights | const_pos | cheap_yaw | cheap2_lean | cheap2_lean_ts | cheap2_lean_ts03 | cheap_gp | cheap2_gpc |
|---|---|---|---|---|---|---|---|
| s3 rooms (56) | 2.51 | 2.28 | 2.29 | 2.34 | 2.41 | 2.15 | 2.03 |
| s3 warehouses (16) | 10.01 | 5.71 | 5.70 | 5.04 | 5.01 | 5.42 | 5.23 |
| s3 forests (16) | 5.92 | 4.09 | 4.12 | 4.05 | 4.11 | 3.89 | 3.94 |
| s4 big scenes (16) | 7.25 | 5.07 | 5.04 | 4.88 | 4.95 | 4.77 | 4.71 |
| stage-2 test (144) | 2.64 | 2.39 | 2.40 | 2.41 | 2.44 | 2.17 | 2.12 |
| L-levels (96) | 4.19 | 6.28 | 6.34 | 6.70 | 5.99 | 5.02 | 5.35 |
| worst frame (fuel, sandbox) | 24 | 342 | 178 | 179 | 182 | 12,886 | 13,471 |

Selection used the s3 dev sets and the agile/normal dev sets only. The thrust scale helps in big scenes and costs a
little in rooms. The GP context inputs give a small gain on every agile group.

## Tried, not adopted

- Vision: direct sparse-flow translation direction (192 grid pixels, translation-only least squares with gyro
  derotation). Its direction was good (cos ~0.9 after smoothing), but combining it with the nose prior gained
  only ~0.07 m for thousands of fuel. Yaw bias from the same flow is confounded with sideways translation
  (error 0.027 rad/s, about the size of the bias itself).
- Accelerometer velocity (tilt from gyro with a Mahony-style pull toward the thrust axis): tilt errors of
  3-15 degrees make it worse than the speed prior. Even with the true attitude it barely beats the prior.
- A linear regression of forward speed (correlation 0.70 with the true speed, vs 0.47 for the rule) did not improve
  ATE. With 64 features the RFF regressor was no better than the rule either.
- Using the GP predictive variance as a shrink factor, or adding a lateral-velocity output: no gain on dev.
- Vertical position from the thrust (double integration, with a fitted or even the true per-flight accelerometer bias):
  no better than a constant height. Vertical error is a large part of the error in big scenes.
- Tilt and velocity Kalman filter (gravity direction from the gyro, horizontal acceleration g * tilt, the speed rule or
  GP as a pseudo-measurement, x/z gyro bias states): worse than the GP alone. Even the true gyro bias leaves too much
  tilt drift. Even the true tilt only gets to 2.87 m (GP 3.06, true speed 2.2 on the 88 s3 flights).
- Per-flight speed scale from flight statistics fitted on the training flights, a rate-limited speed ramp after turns,
  longer GP windows (3 s), and leaky tilt and velocity GP inputs: no robust dev gain.
- 8 extra warehouse training flights for the GP: no significant change.
- Lean step with 5 of 10 gyro rows: some warehouse flights got much worse. Kept all 10 rows (5 rows saves 15 fuel).
