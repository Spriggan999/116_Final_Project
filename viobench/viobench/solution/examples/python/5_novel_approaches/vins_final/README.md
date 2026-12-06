# vins_final: the submitted 5-member VINS ensembles

Sliding-window VINS-Mono-style estimator (IMU preintegration, LK tracking, per-feature log-depth prior, relocalisation
map `vmap.inc`) run as a 5-member ensemble (`make_ens.py`, positions averaged). Same estimator as `../vins_fast`, plus
the later components below. Build with `build_final.sh` (needs the viobench native runtime like the other examples).

| Build | Components | File |
|---|---|---|
| vins+5 | DUP MOV FAR FC MP OS SFV | `vins_plus5.wasm` |
| vins+6 | vins+5 with MAH_PRED only on rigs with a nonzero camera-IMU translation (`-DMP_GATE=1`) | `vins_plus6.wasm` |
| vins+7 | vins+5 with `MAH_PRED_RTRIG=3` (second LK start more often) | `vins_plus7.wasm` |

Components:
- **DUP**: a repeated frame (a dropped frame filled with the last image) is not tracked; rotation and flow prediction carry over.
- **MOV**: moving-start detector; when the flight starts in motion, use a looser depth prior and a velocity seed.
- **FAR** (`DPF_AP_FAR=4`): wider depth prior for far features.
- **FC** (`MAP_NCC_FAST=1`): cheaper NCC in map relocalisation (bit-identical output, less fuel).
- **MP** (`MAH_PRED=2`): if a feature's LK result is poor, retry LK from its IMU-predicted position and keep the better fit.
- **OS** (`RF_OS_ON=1`): depth prior 4x wider on the far side when the scene centre is deeper than 6 m (open forest).
- **SFV** (`SF_V_ON=1`): start-velocity prior from the first frames.

Max fuel per frame in the sandbox is about 6.3-6.4 M for all three.
