# Lite-specific hybrid experiments

These five models add one component each to the exact snapshot of
`../../2_deterministic/solution_lite.cpp`. The original 11-patch cap, 12×8 grid,
four patch subsets, 11-frame schedule, dedicated direction-update frame, and
float32 EKF covariance remain the basis of every variant. Full-estimator hybrid
weights and training traces are not transferred into this profile.

| Model | Neural architecture | Parameters | Lite-specific change |
|---|---|---:|---|
| `solution_lite` | None | 0 | Unmodified deterministic reference |
| `lite_patch_quality` | 6 → 4 ReLU → 1 MLP | 33 | Reranks only the 15 texture-shortlisted candidates; does not infer on all 96 grid cells |
| `lite_patch_tracker` | Conv(2,2,3,stride 2), flatten 18 → 4 ReLU → 2 | 124 | Predicts a bounded ±1.5 tracking-pixel initial correction, then performs one LK refinement |
| `lite_measurement_confidence` | 8 → 4 ReLU → 2 MLP | 46 | Direction/displacement variance multipliers bounded to 0.5–4 |
| `lite_compute_controller` | 8 → 4 ReLU → 3 MLP | 51 | Chooses (7 patches, 1 LK iteration), (9, 2), or (11, 3); never raises the baseline patch cap |
| `lite_translation_scale` | 8 → 4 ReLU → 1 MLP | 41 | Displacement multiplier bounded to 0.75–1.5 |

All changes are isolated. Confidence and scale infer once per valid visual
window on the dedicated update frame. The controller makes decisions on the
keyframe using previous-window features, with the existing conservative fallback
for too few tracks or fast rotation. Patch selection retains classical texture
scores as its starting point. IMU prediction, visual geometry, EKF updates,
initial hover calibration and output conventions are inherited from lite.

Smaller networks do not guarantee lower fuel or ATE. Full-model results showed
that a component can improve aligned ATE while worsening metric-scale error, or
reduce mean fuel without reducing peak fuel. The lite benchmark measures all of
these separately. Confidence and scale replace neither the tracker nor the EKF,
so an accuracy improvement at nearly unchanged fuel is more plausible than a
large compute reduction for those variants.

## Train on one fixed varied dataset

From `examples/python`, with `myenv` active:

```bash
python -u 3_deterministic_hybrid/train_fresh.py \
  --profile lite --generation-workers 2 --epochs 1000 --epoch-patience 40
```

Defaults generate 32 training flights in ProcTHOR scenes 2–17 and 8 validation
flights in scenes 180–183, all 60 seconds with 120° ±15° FOV. Public scene 1 and
held-out scenes 192–199 are excluded. Traces come from **lite**, not the full
estimator: patch acceptance, tracked fractions, covariance behavior, and window
labels differ. Reusing full-model trace shards is invalid. Existing GPU generation,
scene preparation, bounded subprocess collection, early stopping and weight
export are shared with the original profile.

The default run directory is local scratch:
`/tmp/viobench-<uid>/lite_training/`. Set `--out` to choose persistent storage
with sufficient quota. Configure `CONTA_CACHE`/`CONTA_SEARCH_PATHS` if scene
assets should also be downloaded to local scratch. Generation settings and the
lite baseline/hook hashes are fingerprinted. Completed shards and models can be
resumed. Original model weights are backed up under `initial_models/` in the run
folder. Candidate weights are published to `lite/models/` after all five finish.
Use `--no-publish` to keep candidates only in the run directory.

The tiny networks train on CPU; the GPU generates images. Training retains the
same component objectives as the full profile, with lite-specific output bounds.
The controller imitates a conservative heuristic rather than an optimal policy.
The tracker imitates accepted classical matches, predicting only the bounded
initial correction. Epoch stopping concerns component validation loss, not
full-trajectory Mean Sim(3) ATE. No improvement is inferred from convergence alone.

## Compare all six on the public episodes

After training finishes:

```bash
python -u 3_deterministic_hybrid/benchmark.py --profile lite
```

This builds unmodified `solution_lite.cpp` and the five lite wrappers, then runs
each in fresh metered WASM sandboxes on all 10 full public episodes. Default
outputs are `/tmp/viobench-<uid>/lite_benchmark_60s/`:

- `comparison.md` and `comparison.json`: six-model comparison.
- `<model>/results.json`: aggregate and per-episode metrics.
- `<model>/logs/`: estimates, ground truth, per-frame fuel, sandbox reports.
- `manifest.json`: baseline, model binary hashes, episode hashes and training provenance.

Reports include mean unaligned position error, unaligned ATE RMSE, Mean Sim(3)
ATE, peak/mean/percentile fuel, completion counts and failures. The baseline row
is `solution_lite`; display names of variants start with `lite_`. Lower errors
and lower fuel are better. Peak fuel is the website's compute axis; mean fuel is
also useful but is a different quantity.

To resume a failed download/evaluation:

```bash
python -u 3_deterministic_hybrid/benchmark.py --profile lite --resume
```

This verifies model hashes, profile, episode selection, frame count and limits.
New downloads use local scratch; existing home-cache episodes are reused read-only.
Local scratch files are temporary and specific to the current machine.

## Measured public-set result

These are historical results from the previous lite snapshot. The current
snapshot includes the later fuel controls and reuses the same learned weights
through an explicit `baseline_compatibility.json` record. It has not been
rebenchmarked on all ten public episodes. See the parent README's baseline
adaptation section for provenance and fresh-output commands.

All six models completed all ten 60-second public episodes. See
[`public_60s_comparison.md`](public_60s_comparison.md) and the corresponding JSON.
The unchanged baseline exactly reproduces the saved lite report: Mean Sim(3)
ATE 0.681981 m and maximum fuel/frame 44,800.

The confidence variant reached 0.620050 m (about 9.1% lower aligned ATE), with the
same maximum fuel and approximately 0.12% higher mean fuel. Its mean unaligned
position error also improved, from 1.889801 m to 1.714385 m. The scale variant
improved aligned ATE to 0.646462 m at the same peak fuel, but worsened unaligned
mean error. No variant reduced peak fuel while also improving aligned ATE.
The controller reduced average fuel with worse ATE; the CNN tracker substantially
worsened accuracy. These results are specific to the ten public episodes and
are not evidence of performance on unseen scenes.

All five fits met the configured component-validation plateau criterion.
`training_summary.json` records epochs and losses; per-model `training.json`
files contain the full curves and provenance. Test coverage includes lite
baseline trajectory parity, all five WASM builds, and C++/PyTorch inference parity.

## Files

`base/solution.cpp` is the byte-identical lite snapshot. `../lite_profile.py`
generates `common/estimator.inc` using checked anchors. `common/network.h`
implements the smaller CNN/MLPs without PyTorch at inference. Each
`models/<component>/` contains its wrapper, trained weights, checkpoint and
training provenance after training. Original full-profile artifacts remain separate.
