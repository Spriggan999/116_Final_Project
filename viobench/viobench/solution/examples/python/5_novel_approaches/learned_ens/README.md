# learned_ens: ensembles of learned_lin (s3_rb configuration)

Snapshot of `../learned` (solution.cpp, params.h, speednn.h, policy headers, lin/, tools/flags.sh, tools/host_run.cpp) taken
2026-12-03 01:02. Only change: `#pragma once` in params.h / speednn.h is skipped when `ENS_MEMBER` is defined.

- `make_ens.py OUT.cpp "FLAGS m0" "FLAGS m1" ...`: one source that includes solution.cpp once per member, each in its own
  namespace with its own `#define`s (base = learned_lin_s3_rb flags; all macros `#undef`'d between members). Output = mean
  position, sign-aligned normalized mean quaternion, mean twist; a failing / non-finite member is dropped.
- `build_ens.sh host|wasm NAME "FLAGS" ...`: host replay binary `/tmp/learned-<uid>/bin/host_lle_NAME` or `NAME.wasm`.
- `build_list.sh host|wasm K NAME`: first K members of the fixed list. `learned_lin_e{2,3,4,6}.wasm` = K 2/3/4/6.

## Member list (chosen on development flights only)
(1) rb, (2) `SPEED_DEPTH=8`, (3) `MIN_EIG=8 TRK_MIN_DIST=8`, (4) `GRID 14x10 SPEED_DEPTH=5`, (5) `PAR_SPEED_REL=0.4 SPEED_DEPTH=5`,
(6) `GRID 12x9`. Greedy forward selection on 156 development flights from 33 candidates whose single-member worst frame is at most
about 60k and which pass a stress check (20-degree IMU mount tilt, mean at most 1.25x rb). The static / combo / rl policy members
failed that check (tilt 20: 32-38 m vs 9 m) and diverge on two EuRoC flights.

## Results (mean unaligned ATE, m; offline average of member host replays = ensemble output positions)
| K | dev 156 | test 273 (better than rb) | sim big scenes + rooms (s3/s4, 64) | realistic camera (56) | agile rooms (144) | EuRoC (9) |
|---|---:|---:|---:|---:|---:|---:|
| 1 (rb) | 2.606 | 2.610 | 3.339 | 3.341 | 1.859 | 4.886 |
| 2 | 2.505 | 2.581 (157) | 3.294 | 3.297 | 1.847 | 4.800 |
| 3 | 2.467 | 2.483 (191) | 3.262 | 3.291 | 1.687 | 4.663 |
| 4 | 2.450 | 2.429 (201) | 3.215 | 3.257 | 1.616 | 4.702 |
| 6 | 2.429 | 2.415 (205) | 3.210 | 3.222 | 1.605 | 4.693 |

Single members' worst frame ~57-60k (fuelprof, 6 feeds), and per-phase maxima are flat (55-58k), so an ensemble's worst frame is
expected near K x 59k (not measured in the sandbox). The gain is much smaller than for vins_fast (-7 % vs -25 %): averaging all 24
usable candidates gives only -4 % on dev. Most of learned_lin's error (scale and heading in big scenes) is shared by all members.
