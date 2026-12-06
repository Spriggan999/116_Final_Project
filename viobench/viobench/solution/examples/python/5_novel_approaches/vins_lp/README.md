# vins_lp: learned IMU velocity prior for the vins ensemble

Copy of `vins_hix` (ensemble `vins_hi_e5_k_os101`) with an optional learned velocity prior (TLIO/RoNIN style).
All new code is behind `LVP` (default 0). The default build is code-identical to `vins_hi_e5_k_os101`
(same `llvm-strip` hash).

## What it does (`-DLVP=1`)
- Each step keeps the frame mean of the raw IMU rows and the estimated attitude in a ring buffer (`LVP_WIN` frames).
- When a window frame is created, a small ReLU MLP maps the window of gravity-aligned IMU (expressed in the
  current heading frame: forward, lateral, up) to a 3D velocity and a per-axis sigma.
- The prior enters `add_unary` in one of two ways:
  - extra information on the frame velocity, `1/(LVP_KS * sigma)^2` per `VP_DT` of window time (axes chosen by `LVP_AXES`);
  - `LVP_CTR=1`: the existing zero-mean velocity prior keeps its information but is centred on the network velocity
    (use with `LVP_AXES=0`).
- Other flags: `LVP_FLOOR`, `LVP_KEEP`, `LVP_GATE`, `LVP_RST`, `LVP_HDR` (weights header).

## Weights
| Header | Training | Notes |
|---|---|---|
| `lvp_p60.h`, `lvp_weights.h` | nose-first flights, true heading frame | learns "velocity along the nose"; harmful when yaw is decoupled |
| `lvp_ya60n.h` | random heading frame per sample (yaw augmentation), yaw-rate input removed, 60 frames, 64 hidden | heading-free |
| `lvp_ya120n.h` | as above, 120 frames, 128 hidden | |
| `lvp_ya60.h` | yaw augmentation, yaw-rate input kept | |
| `lvp_ya2_60n.h` | as `lvp_ya60n.h`, more decoupled-yaw training flights | |

The simulator's accelerometer has no rotor-drag term, so absolute velocity is not observable from the IMU; the
networks only learn motion statistics (validation RMSE about 0.5 m/s per horizontal axis on decoupled-yaw flights,
versus about 0.13 m/s for the visual-inertial estimate).

## Result
No variant improved the ensemble beyond noise on the development sets (best: about -0.004 m on 305 flights,
se about 0.014); full-strength priors are clearly worse. See the evaluation notes kept with the experiment data.
