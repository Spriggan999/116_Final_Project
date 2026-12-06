# vins_real: real-camera effects on the vins_hi_e5_k_os101 ensemble

Copy of `../vins_hix` (same scripts; host binaries are named `host_vreal_NAME`). New flags in `solution.cpp`, all default
off. The default build is code-identical to `../vins_hix/vins_hi_e5_k_os101.wasm` (llvm-strip md5 8a44c08a...).

Question: which effects of real recordings (as opposed to the simulator) hurt this estimator, and can a flag remove them
without costing accuracy on simulated flights? Method: inject one effect at a time into host replays of dev flights
(simulated rooms / warehouses / forests and EuRoC MAV), measure the base estimator's loss, then test a fix with paired
per-flight comparisons. All numbers are mean unaligned ATE (m) unless marked otherwise.

## 1. Sensitivity of the base estimator (injected effects)

| effect | size | mean ATE change | notes |
|---|---|---:|---|
| principal point | 1 px / 2 px / 5 px | +11 % / +36..42 % / +118 % | wide FOV (110-135 deg) sims; EuRoC (70 deg) insensitive |
| focal length | 1 % / 3 % | +15..23 % / +50..78 % | |
| residual radial distortion k1 | 0.01 | +30..42 % | |
| camera-IMU rotation | 0.5 deg / 1 deg | +6..7 % / +7..12 % | |
| camera-IMU time offset (image stamp late) | 20 / 40 / 80 ms | +62 % / +255 % / x5 | |
| time offset (image stamp early) | 20 ms | +18 % | |
| rolling shutter readout | 20 / 30 ms | +14 % / +24 % | |
| frame stamp jitter (sd) | 6 / 12 ms | +18 % / +115 % | warehouse +70 % / +182 % |
| auto-exposure gain changes | sd 0.05 | +16 % | |
| extra IMU noise | | ~0 | |

The calibration sensitivity comes from the wide field of view, not from IMU noise: EuRoC stays insensitive to the same
intrinsic errors even with simulator-level gyro noise added.

Real episodes are put on the 20 Hz timeline by `viobench/tools/datasets/regularize.py`: a dropped frame is filled with a
repeat of the previous image (stamp advanced by one interval). EuRoC V2_03 has 406 such repeats (single repeats in
half-rate stretches). With the scheduled pipeline, most of them fall on frames that start a solve cycle (new window
frame), so whole stretches of the window get no image observations.

## 2. Flags

| flag | what | result |
|---|---|---|
| `DUP_ON`, `DUP_HOLD`, `DUP_RS` | repeated image: not tracked, no observations or detection on it; the gyro rotation and flow prediction carry over to the next frame. `DUP_HOLD=1`: a repeat that would start a solve cycle is skipped (IMU only) and the next frame starts it. Detection: `DUP_ON=1` 64 sampled pixels (fires on near-hover frames: rejected), `2` + pixels at tracked corners (same problem), `3` byte-exact comparison of every 4th row (exact, but +555k fuel per frame for the five members), `4` 64 samples and a multiplicative hash of every `DUP_RS`-th row (chosen, `DUP_RS=32`, +50k fuel). `DUP_MAXRUN` treats longer runs as ordinary frames (not used) | chosen, see section 3 |
| `TD_ON`, `TD_EST`, `TD_MAXP=0`, `TD_KI` | camera-IMU time offset (image stamp later than capture) estimated online: derotated LK residual flow regressed on the one-frame-late gyro change, scalar filter; IMU samples held back by the estimate | large gains under injected offsets, neutral to slightly better without; see section 3 |
| `TD_OBS` | positive offsets via an observation shift | costs at zero offset, rejected |
| `RS_EST` | joint offset / readout-time estimate | no gain with rolling shutter, worse on global shutter, rejected |
| `RAD_ON` (`RAD_A`, `RAD_B`) | reprojection noise grows with the radius (calibration allowance) | worse under calibration errors, rejected |
| `CAL_EST` (`CAL_MASK`, `CAL_KI`, ...) | online focal scale / principal point / k1 / camera-IMU rotation from the window residuals (alternating with the solve) | moves the right way but slowly; principal point and rotation trade off; worse than base under injected errors, rejected |
| `TJ_ON`, `TJ_SIG` | reprojection noise grows with image speed (stamp jitter allowance) | worse with and without jitter, rejected |
| `IMU_AD` | IMU noise adaptation | rejected (vibration inflates the estimate) |

## 3. Results

Builds (`bld.sh`-style: the five e5_k members with the same extra flags):
- `vreal_dup` = `-DDUP_ON=4 -DDUP_RS=32 -DDUP_HOLD=1`
- `vreal_td_dup` = `vreal_dup` + `-DTD_ON=1 -DTD_EST=1 -DTD_MAXP=0.0 -DTD_KI=0.3`

Repeated images (base estimator: 3 % of frames repeated +21 %, 10 % +202 %):

| set | base | vreal_dup |
|---|---:|---:|
| dev, 10 % injected repeats (yaw-dev, euroc-mh, s3-warehouse-dev, real2-dev; 38) | 1.427 | 0.560 (37/38 better) |
| dev, 30 % injected repeats (38) | 5.710 | 0.672 (38/38) |
| dev flights without repeats | | bit-identical |
| simulated dev/train flights with natural repeats (renderer freezes while moving; 16) | 0.752 | 0.699 |
| test sets, 230 flights (12 simulated sets + yaw-test + real2-test) | 0.348 | 0.350 (+0.4 %, se 1.9 %) |
| EuRoC V2_03 (406 repeats in half-rate stretches, test) | 1.397 | 0.139 |

On the simulated test flights with natural freezes the result is neutral (fresh-hard +10 %, test2-hard +6 %, s3-forest-test
+10 %, from the few flights that contain freezes); the clear gains are on dropped frames filled with repeats.

Time offset (image stamp later than capture): the TD flags alone vs base under injected -20 / -40 / -80 ms: -15 / -34 / -65 %
(dev sims + real dev). `vreal_td_dup` vs base unperturbed: dev 143 flights -5.6 % (se 5.6 %); test 230 flights +0.1 % (se 3.4 %); real2-test -16.7 % (V2_03 included).
The unaligned errors of the M3ED forest flights change by up to a factor 2 with the start frame alone, so those flights do
not separate the variants.

Fuel (official runner, 6 fuel episodes + one episode with 288 repeats): base 6,296,693; `vreal_dup` 6,346,539 (+0.8 %);
`vreal_td_dup` 6,323,591 (+0.4 %). `viobench check` ok for both.
