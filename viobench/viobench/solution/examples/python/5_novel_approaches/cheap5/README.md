# cheap5: the 61-fuel IMU-only heading follower for any camera mount

A copy of `../cheap3` (see `../cheap3/README.md` for the LEAN3 slice scheduler and `../cheap/README.md` for the model).
cheap3's fast path only ran when camera y was exactly +-IMU z. Any other mount fell back to a per-frame step at about
370 fuel, which also moved along the camera's z axis and so tilted the trajectory. cheap5 runs the same 61-fuel
scheduled step for every mount.

## What changed (`-DL3MAP=1`, the default here)

- **The model runs in IMU axes.** The yaw rate comes from the IMU gyro axis that points up, and the drone moves along
  the IMU axis that points to the nose, in a level start frame. Both axes are chosen once in `init`:
  - up is the signed IMU axis nearest to the camera's -y, assuming the camera is roughly level;
  - the nose is the nearest remaining signed axis to the camera's z;
  - for the standard mount these are IMU z and IMU x. An IMU with x up, as in EuRoC, also works.

  Internally the state is still (x, z) in the axes S of a level camera looking along the nose (yaw reads as minus the
  rate about up), so the rule constants (the yaw-limit clusters, speed and leash) are unchanged.
- **Per-axis phase copies.** `gen.py` writes one copy of the phases per gyro column (z, x, y), and `init` starts the
  phase counter in the matching copy. Choosing the axis therefore costs nothing per frame; the `br_table` just has
  24 entries.
- **Output mapping.** `l3_init` builds the output map M = R_cam_imu S^T from `T_cam_imu`. The output is
  `M (x, 0, z)`. If `T_cam_imu` is missing or is not a rotation, the standard mount
  is used.
  - Two slices apply it once per group: `m01` updates output x and y as one SIMD pair, `m2` updates output z.
  - The result is cached in linear memory. Each frame copies it with one 16-byte and one 8-byte load and store, the
    same cost as before.
  - The constant height (1 cm) and the camera lever arm are left out. An 8 cm offset costs about 1 % on the
    selection sets.
- **Rows.** The two mapping slices take about 22 fuel per group. Schedule 4 therefore reads 15 gyro rows per group
  instead of 22: `fin+m01:0 r+m2:2 ev:3 kc:1 b+urot:2 head:1 x:3 z:3`.
- **Code generation.** `gen.py` now sets the next phase first in each case. Otherwise clang sank the phase store and
  hoisted the gyro total, which added about 7 fuel per frame.
- **Optional speed gate (`-DL3GATE=1`, schedule 5, 11 rows).** It tracks the fraction of 0.4 s groups that fall into a
  yaw-limit turn, as an EMA with time constant `GTH` = 30 s, starting at `GHI` = `GH1`. The rule speed is capped by a
  ramp in that fraction: 0 at `GH0` = 0.08, the full rule at `GH1` = 0.18.
  - Agile flights turn at the limit in 25-70 % of the groups, so the cap rarely bites.
  - Slow, windy or wandering flights sit at 7-16 %, so the estimate stays near the start. The rule speed would
    otherwise carry it away; without the gate the model is about 2x worse than standing still on such flights.

## Builds

| build | flags | worst frame | mean |
|---|---|---|---|
| cheap5_lean | `-DLEAN3=1` | 61 | 59 |
| cheap5_safe | `-DLEAN3=1 -DL3GATE=1` | 61 | 58 |

The worst frame is the same for every mount: the mount only changes the numbers in M.

```bash
./build_wasm.sh OUT.wasm -DLEAN3=1 [-DL3GATE=1]
./build_host.sh NAME -DLEAN3=1 [-DL3GATE=1]
python3 gen.py "<s1>" "<s2>" "<s3>" "fin+m01:0 r+m2:2 ev:3 kc:1 b+urot:2 head:1 x:3 z:3" \
               "fin+m01:0 r+m2:2 ev:0 kc:0 b+urot:2 head:1 x:3 z:3" > sched.h   # schedules 1-3 as in cheap3
```

## Results

Host replay, mean unaligned ATE in m. The tilted mounts are the selection flights re-expressed for another camera
mount: the IMU is unchanged, and `T_cam_imu` and the truth are transformed. The reference model is cheap3_lean,
which takes its per-frame generic step on these mounts.

| selection flights (92) | cheap3_lean | cheap5_lean |
|---|---|---|
| standard mount | 3.506 | 3.559 |
| camera pitched up 20 deg | 4.378 | 3.558 |
| roll 5 deg | 3.597 | 3.559 |
| pitch 15 / roll 3 / yaw -4 deg + 8 cm offset | 3.928 | 3.593 |
| pitch 12 deg (float32 quaternion) + 5 cm offset | 3.775 | 3.580 |

Speed gate, selection sets (cheap5_lean -> cheap5_safe):

| set | cheap5_lean | cheap5_safe |
|---|---|---|
| s3 weighted | 3.955 | 4.135 |
| agile | 2.394 | 2.261 |
| normal (slow) | 5.218 | 3.175 |
| slow / windy / noisy levels | 8.941 | 4.335 |
| fast levels | 3.963 | 3.820 |

Standing still scores 6.257 / 2.724 / 2.789 / 3.213 / 5.243 on the same five sets.

On real EuRoC flights (9; handheld/drone motion, IMU x up), standing still scores 4.65, cheap5_lean 15.7 and
cheap5_safe 6.6. A rule model of an autopilot does not fit motion that is not an autopilot's.

Sandbox, 6 agile episodes (2 rooms, 2 warehouses, 2 forests):

| build | ATE | worst frame |
|---|---|---|
| cheap3_lean | 5.032 | 61 |
| cheap5_lean | 5.202 | 61 |
| cheap5_safe | 5.586 | 61 |

On 3 EuRoC episodes (the IMU x-axis copy of the phases), both builds also have a worst frame of 61.
