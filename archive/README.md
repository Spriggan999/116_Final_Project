# archive: experiment, data-generation and encoder code (end of project)

These are the work folders that lived outside the repo during the project, copied here so they are kept. The scripts still
point at their original locations (`/var/tmp/realism-<uid>`, `/var/tmp/novel-approaches-<uid>/private`,
`/tmp/learned-<uid>`), so you may need to adjust paths before running them.

The submitted models, with their sources and build scripts, are in
`viobench/viobench/solution/examples/python/5_novel_approaches/` (`vins_final/`, `vins_gated/`, `vins_fast/`, `vins_hik/`, ...).

**Not included:** data (episodes, replay feeds, rendered scenes, downloaded assets), logs and result files, notes,
third-party code (Infinigen, TRELLIS, SAM 2 / SAM 3D / 4DAnything, Depth Anything 3, upstream viobench), Python
environments and credentials.

| Folder | Contents |
|---|---|
| `experiments/` | One folder per vins experiment: patched `solution.cpp` / `make_ens.py` copies, build scripts (`build*.sh`), and analysis tools. Examples: `accuracy2` (FAR), `realforest` (OS), `startfix` (SFV), `oldideas` (MP), `fuelcut`/`fuelwork` (FC, fuel profiling), `oracle2` (oracle bounds), `takeoff`, `mapdrift`, `splatmap`, `cheap*` (IMU-only cheap models), `da3` (Depth Anything 3 pose reference), `acc`/`lf`/`rb`/`lens` (fuel profiling, robustness and ensemble-selection tools). `kernels.patch` / `solver.patch`: the fast linear-algebra kernels and solver experiments. |
| `scenes/` | Procedural scene generators. Warehouses: `scenegen.py` (v1) to `scenegen8.py`. Forests: `scenegen.py` (v1) and `forest_ig.py` to `forest_ig6.py` (trees and bushes from Infinigen, placed by our own layout code). Infinigen asset tooling (`ig_*.py`, `ig_*.sh`), baked ambient occlusion (`ao_bake.py`), GLB tools, Poly Haven / ambientCG fetch and convert scripts. |
| `learned_3d/` | Image-to-3D props (TRELLIS, SAM 3D Objects, 4DAnything): fetch, masking and GLB-conversion scripts, plus our compatibility shims. |
| `flight_generation/` | Episode generators for HyperDrone: agile and normal autopilot flights, motion-blur and realistic-camera models (`blur_camera.py`, `real_camera.py`), set-generation scripts (`gen_*.sh`). |
| `real_data/` | Converters from real datasets to viobench episodes and replay feeds: EuRoC (`convert_euroc.py`, `real2/tools/pipe_euroc*.sh`), M3ED (`real2/tools/convert_m3ed.py`), UZH-FPV (`real2/tools/convert_uzhfpv.py`), plus real-flight evaluation tools. |
| `encoder/` | Multi-task visual encoder: `lib/` (model, losses, data), `train.py`, `eval.py`, `export.py`, `configs/`, `student/` (wasm-sized students and C++ SIMD inference kernel), `downstream/` (estimator integration and gate checks), `temporal/` (ConvGRU temporal teacher), `tools/` (dataset building, including the MidAir and TartanAir converters). See `encoder/README.md`. |
| `models/wasm/` | Built candidate and intermediate ensembles not stored elsewhere in the repo, e.g. the vins+5 lineage (`..._os101.wasm` up to `..._os4.wasm`), `cheap3_lean.wasm`, the gated variants `gF` / `gG1R` / `gmf16`. |
| `models/encoder/teacher-s-v3b.pt` | Best encoder teacher (v3b, 5.7 M parameters). Weights, EMA weights and config only (optimizer state removed). Load with `encoder/eval.py:load_model`. |
| `tools/` | Remaining helpers (`make_video.sh`, an older `solution.cpp` snapshot). |
