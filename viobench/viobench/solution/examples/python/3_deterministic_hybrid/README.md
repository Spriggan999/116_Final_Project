# Five separate deterministic/neural hybrids

Each model adds exactly one neural component to the same C++ visual-inertial
estimator in `../2_deterministic/solution.cpp`. All use the baseline's IMU
integration, 18-state error-state EKF, calibration, gyro-guided patch geometry,
forward-sign prior, and 13-value camera-state output. There is no Python or
PyTorch inference in the measured models: trained float32 weights and small
inference loops are compiled into WASM and charged fuel.

| Model | Added network | Trainable parameters | Changed component | Components retained |
|---|---|---:|---|---|
| `2_deterministic` | None | 0 | Reference estimator | Texture ranking, 20 patches, up to 3 LK iterations, fixed measurement noise, fixed parallax-depth proxy |
| `patch_quality` | MLP 6 → 8 ReLU → 1 | 65 | Reranks texture scores using predicted track success | Classical extraction and tracking, 20-patch budget, EKF and fixed displacement proxy |
| `patch_tracker` | Conv 2×8×8 → 4×3×3, flatten → 8 ReLU → 2 | 390 | Predicts an offset from a template/search pair, followed by one LK refinement | Classical selection, patch budget, geometry, EKF and fixed displacement proxy |
| `measurement_confidence` | MLP 8 → 8 ReLU → 2 | 90 | Predicts direction/displacement variance multipliers, bounded to 0.25–16 | Classical selection, tracking, budgets and displacement mean |
| `compute_controller` | MLP 8 → 8 ReLU → 3 logits | 99 | Selects (8 patches, 1 LK iteration), (14, 2), or (20, 3) for the next window | Classical texture scores, LK, measurement noise, EKF and displacement proxy |
| `translation_scale` | MLP 8 → 8 ReLU → 1 | 81 | Multiplies the parallax displacement proxy by a learned factor bounded to 0.5–2 | Classical selection, tracking, budgets, direction estimation and EKF |

The five changes are **not stacked**. A quality model does not also use the CNN,
and a scale model does not also use learned covariance. The tracker retains the
same final correction-radius gate as the reference. If its input crop is invalid,
tracking can still fail, as in the reference. The controller uses the last valid
window's features; insufficient tracks or fast rotation force the full budget.

## Broader targeted training

[`DIVERSE_TRAINING.md`](DIVERSE_TRAINING.md) documents `train_diverse.py`, which
trains only lite confidence and normal translation scale on a shared varied
ProcTHOR/HSSD dataset with physical motion, camera, photometric and IMU variations.
It keeps separate profile traces, fixed validation scenes, and original weights.

## Lite baseline

Five smaller, isolated adaptations of these components are available under
[`lite/`](lite/README.md), targeting `2_deterministic/solution_lite.cpp`.
Use `train_fresh.py --profile lite` and `benchmark.py --profile lite`; their
weights, traces, baseline snapshot and benchmark outputs are separate from the
original full profile. The lite README documents network sizes and controls.

## Run the comparison

From `examples/python`, with `myenv` active:

```bash
python 3_deterministic_hybrid/benchmark.py
```

This compiles all six models and runs every model on each of the **same 10
public episodes, at their complete 60-second length** (1,200 frames at 20 Hz;
59.95 seconds from the first to last frame center). Each model starts in a fresh
WASM sandbox for each episode. Downloads use VIOBench's standard conta cache.
No GPU or simulator is needed for evaluation.

Outputs are in `3_deterministic_hybrid/benchmark_60s/`:

- `comparison.md`: table of all six models' measured errors and fuel.
- `comparison.json`: the same results, with episode-level metrics.
- `manifest.json`: episode hashes, binary hashes, baseline hash, training provenance.
- `<model>/results.json`: official summary plus mean unaligned errors.
- `<model>/logs/<episode>/`: report, estimates, fuel samples, ground truth arrays.

Reported metrics include equal-per-episode mean Sim(3) ATE RMSE, mean unaligned
position-error magnitude, mean unaligned ATE RMSE, maximum/mean/median/P95/P99
step fuel, total step fuel and total initialization fuel. Failed episodes remain
in the comparison and use the official missing-state penalty. Partial progress
is saved after each episode; completion counts identify incomplete runs.

For a build check or explicitly short verification:

```bash
python 3_deterministic_hybrid/benchmark.py --build-only
python 3_deterministic_hybrid/benchmark.py --smoke-frames 120
```

The latter writes to `benchmark_smoke/` and labels its outputs as smoke results.
`--models` can select a subset. `--episodes` accepts alternative local archives or
hashes; such a run is not the full public-set comparison.

## Download quotas and resuming evaluation

New benchmark downloads default to `/tmp/viobench-<uid>/conta`, with existing
`CONTA_CACHE` or home-cache files searched read-only. `--cache-dir` selects a
different download location. Nothing is deleted from the old cache. Local scratch
is temporary and host-specific.

To resume an interrupted benchmark, use its output directory and `--resume`:

```bash
python 3_deterministic_hybrid/benchmark.py --out /path/to/results --resume
```

Resume verifies the episode selection, smoke/full mode, model binary hashes and
sandbox limits before reusing saved per-episode reports and fuel arrays. If home
quota is full, copy the existing output directory to local scratch first and
resume there. This retains completed evaluations while writing new outputs off
home storage. Existing archived episodes do not need to be copied.

## One fixed dataset, then early stopping

Activate `myenv` on the NVIDIA machine and run from `examples/python`:

```bash
conda activate /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv
python -u 3_deterministic_hybrid/train_fresh.py --epochs 1000 --epoch-patience 40
```

The script generates a varied dataset **once**: two 60-second flights for each
of 16 training scenes (ProcTHOR 2–17), plus two flights for each of four separate
validation scenes (180–183). That is 32 training flights and 8 validation flights.
The public scene 1 and held-out 192–199 are excluded. Images are 640×480 at 20 Hz,
IMU is 200 Hz, FOV is 120° ±15°, the route has 48 waypoints, and the initial hover
lasts one second, matching the public generator settings. Scene preparation uses
the existing empty-primitive repair helper.

After generation, each model trains independently on these same fixed traces.
AdamW, gradient clipping, and learning-rate decay are enabled. Training stops
when validation loss has not improved by at least 0.0001 for 40 epochs, or at the
1,000-epoch safety cap. The incumbent is scored before updates and best weights
are retained. CNN training pairs receive label-consistent flips and contrast
augmentation; validation pairs remain unchanged. Controller targets remain a
conservative heuristic, rather than an optimal compute policy.

There are **no repeated fresh-data rounds**. Each model stops separately. The
`fixed_state.json` file distinguishes `validation_plateau` from `max_epochs`.
A component-loss plateau does not prove a global optimum or lower trajectory ATE.

The default directory is `3_deterministic_hybrid/fresh_training/`:

- `initial_models/`: backup of weights before training.
- `models/`: validation-best candidates, loss/LR curves, and metadata.
- `traces/`: fixed training/validation traces and generation provenance.
- `dataset.json`: dataset fingerprint and sampling settings.
- `fixed_state.json`: per-model completion and stopping reasons.

Simulation uses the GPU; the small networks train on CPU. Images are spooled
temporarily and released after processing. Only compact patch pairs, statistics,
and ground-truth labels are retained. Active model weights are updated after all
five candidates finish; use `--no-publish` to keep candidates only in the run folder.

Rerun the same command to reuse completed generation and model checkpoints.
Models that already plateaued are skipped. If a model reaches its epoch cap,
increase `--epochs` and rerun to continue it. An interrupted model starts again
from its last saved best checkpoint; optimizer state is not resumed. The script
also reuses dataset-index-zero shards from the previous multi-round implementation;
additional old rounds are excluded. Dataset fingerprints prevent silently changing
samples during a run. Changing generation or sampling settings requires a new
`--out` directory. Completed cached datasets need no GPU regeneration.

```bash
# Inspect configuration without starting generation.
python 3_deterministic_hybrid/train_fresh.py --plan

# Train from the complete cache without invoking the simulator.
python -u 3_deterministic_hybrid/train_fresh.py --reuse-traces

# Evaluate trained weights on the 10 full public episodes.
python 3_deterministic_hybrid/benchmark.py
```

To overlap GPU simulation with CPU extraction and image I/O, run two scene
collectors concurrently:

```bash
python -u 3_deterministic_hybrid/train_fresh.py --generation-workers 2 --epochs 1000 --epoch-patience 40
```

This scheduling option can be changed without invalidating completed cached
scenes. Each collector still simulates two flights per scene; increasing
`--instances` alone would generate surplus flights when only two are requested.
One scene runs first to warm the JIT cache, then up to two independent collectors
run in isolated subprocesses, following the existing streaming collector pattern.
Their CPU threads are bounded, and interruption terminates their process groups.
Use one parent training command at a time; stop an existing run before restarting
with different worker settings. Finished shards are reused.

Per-scene worker logs are in `generation_logs/`; `generation_timing.json` records
elapsed times. Parallel generation may help when host synchronization, image I/O,
or CPU extraction leaves the GPU idle; it does not guarantee GPU saturation or a
particular speedup. Extra workers also use more GPU/host memory. Start with two,
and reduce to `--generation-workers 1` if resource contention or memory errors
occur. Neural training remains on CPU because these networks are very small.

The default reservoir retains at most 100,000 training patch pairs and 50,000
windows. `--max-train-patches` and `--max-train-windows` change these bounds.
Persistent traces have an 8 GiB limit checked before generating each scene;
temporary frames and downloaded assets need additional space. Controller targets
never join windows from different episodes. Avoid running the public benchmark
while training publishes active weights.

## Training and limitations

The initial trained weights are included in each `models/<name>/weights.h`, with
PyTorch checkpoints and `training.json` provenance. They are experimental
starting points, not a claim of improved accuracy or fuel efficiency.

The available recordings supplied only four usable non-public training scenes:
112–114 for fitting and 115 for validation/model selection. Public scene 1 and
held-out scenes 192+ are explicitly rejected. These recordings use approximately
63.8° FOV, versus 105–135° in the public set. Original captures nearest 20 Hz are
selected and their actual capture timestamps retained; this can alternate
40/60 ms intervals. Both the small dataset and the lens/motion domain shift limit
generalization. Extend training with diverse scenes, camera FOVs, and motions
before drawing architectural conclusions. The fresh-data command above does this on the GPU host; the limitations below describe the included initial weights.

Training targets differ by component:

- **Quality:** binary acceptance of baseline LK matches, not ground-truth match correctness.
- **Tracker:** baseline successful LK offsets (teacher imitation), not independent flow truth.
- **Confidence:** Gaussian NLL on standardized direction and displacement errors,
  using simulator ground-truth displacement. Inputs contain estimator statistics only.
- **Controller:** imitation of a conservative difficulty heuristic for the next
  visual window, not a policy proven to minimize fuel at fixed accuracy.
- **Scale:** ground-truth displacement projected onto the estimated direction,
  restricted to sufficiently consistent positive-direction windows.

Window inputs are normalized parallax, fit residual, tracked/inlier fractions,
predicted displacement magnitude, speed, angular speed, and elapsed window time.
Quality inputs are texture score, patch coordinates, angular speed, speed, and
frame contrast. No test-time model receives ground truth.

To reproduce training using the existing local recordings:

```bash
python 3_deterministic_hybrid/train.py \
  --recordings /var/tmp/hyperdrone-eecs116-aaq/recordings \
  --epochs 40
```

Training uses CPU PyTorch and a host-compiled, instrumented baseline. Data are
split by scene. Validation-best weights are exported into simple C++ arrays.
The exported CNN input layout and all MLP normalization are checked against
PyTorch by `tests/test_hybrids.py`.

```bash
python -m unittest discover -s 3_deterministic_hybrid/tests -v
```

## Source layout

- `base/solution.cpp`: byte-for-byte baseline snapshot.
- `base/previous_solution.cpp`: archived baseline used to train the retained weights.
- `prepare.py`: checked text anchors that generate mutually exclusive hooks.
- `common/estimator.inc`: generated estimator shared by the five wrappers.
- `common/network.h`: framework-free MLP and CNN inference.
- `models/*/solution.cpp`: one explicit mode per model, plus its weight header.
- `train.py`: trace collection, early stopping, training and weight export.
- `train_fresh.py`: one-time GPU dataset generation and independent early stopping.
- `benchmark.py`: identical-episode comparison with official sandbox fuel metering.

The benchmark refuses to compare against a modified baseline until the snapshot
and training provenance are reconciled. Networks may increase maximum fuel even
when they reduce average work; only the metered comparison establishes the tradeoff.

## Baseline location and existing weights

The canonical full and lite baselines now live in `../2_deterministic/` and
include the root versions' bounded ranking and template-subset fuel controls.
Both hybrid snapshots and generated estimators have been updated to those
sources. The full generator now uses the current clone/ranking/measurement
hooks; neural-disabled collection preserves the current baseline trajectory.

The existing `weights.h` and `checkpoint.pt` files are retained unchanged.
Their `training.json` files still identify the actual baseline used during
training. Each profile's `baseline_compatibility.json` separately records the
current inference baseline, archived training baseline, weight/header hashes,
and unchanged feature dimensions, normalization and hook units. This supports
reuse of the existing weights without relabeling them as newly trained weights.
Changed weights or source hashes invalidate that compatibility record.

To reproduce snapshot/code generation and compatibility registration:

```bash
python 3_deterministic_hybrid/adapt_baselines.py
```

The saved `public_60s_comparison.*` files are historical results from the
pre-adaptation estimator. They do not establish accuracy or maximum fuel for
the current sources. The restored `wasm/*.wasm` files are the exact previously
committed artifacts, not newly rebuilt adaptation results. Use fresh outputs
for current-baseline comparisons:

```bash
python 3_deterministic_hybrid/benchmark.py --profile full \
  --out 3_deterministic_hybrid/verification/current_full
python 3_deterministic_hybrid/benchmark.py --profile lite \
  --out 3_deterministic_hybrid/verification/current_lite
```

Append `--build-only` for a compilation check. Existing result directories from
a different baseline are rejected rather than overwritten or resumed. New
training with the updated baseline should use a fresh trace/output directory;
old trace caches and validation scores describe their original estimator.
