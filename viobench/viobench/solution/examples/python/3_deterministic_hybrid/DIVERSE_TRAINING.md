# Broader training for lite confidence and normal translation scale

From `examples/python`, activate the NVIDIA environment and run:

```bash
conda activate /home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv
python -u 3_deterministic_hybrid/train_diverse.py \
  --collector ssm --generation-workers 2 --epochs 1500 --epoch-patience 60 --publish
```

This trains only **lite `measurement_confidence`** and **normal/full
`translation_scale`**. Their architectures and C++ inference paths are unchanged.
Existing weights are backed up; the command publishes the validation-best
candidates for just those two models. Omit `--publish` to keep candidates in the
run directory for review first.

## Fixed coverage dataset

The defaults use 32 training scenes (24 ProcTHOR + 8 HSSD) and 8 separate validation
scenes (4 from each catalog). Public ProcTHOR scene 1 and the existing held-out
ranges are excluded. Every scene receives the following three conditions, with
two independent 60-second flights per condition:

| Condition | Speed range (m/s) | Max acceleration (m/s²) | Max yaw rate (rad/s) | Horizontal FOV | Images | Extra IMU errors |
|---|---|---|---|---|---|---|
| Nominal | 0.45–0.8 | 0.7 | 0.8 | 120° ±15° | Nominal renderer output | None beyond simulator defaults |
| Slow/dim | 0.25–0.45 | 0.35 | 0.4 | 95° ±15° | Lower exposure, gamma/contrast variation, flicker, mild blur/noise | Moderate white noise, bias and bias walk |
| Fast/bright | 0.65–1.0 | 1.0 | 1.1 | 125° ±15° | Higher exposure, gamma variation, flicker, blur/noise | Stronger white noise, bias and bias walk |

These are **192 training flights and 48 validation flights**, generated once.
This is substantially more data than the preceding training runs. Set
`--train-scenes`, `--validation-scenes` and `--episodes-per-scene` to adjust size.
The latter counts flights per scene **per condition**. Two scene collectors run
concurrently; each simulates two flights by default. Each rendered flight is
reused for both native baselines, which extract their own features and labels.

The motion settings override actual supported HyperDrone task parameters; they
are not approximated by relabeling timestamps. IMU corruptions affect sensor
inputs only, preserving timestamps and ground truth. Image augmentation operates
on rendered RGB, not the underlying physical lighting model. Different rooms
supply real scene/texture/illumination differences and different depth layouts.
The script does not force particular depth bins or a specific number of sideways
segments. Turns and motion differences provide lateral image motion; actual
forward/lateral motion and angular-speed statistics are saved per episode so
coverage can be inspected rather than assumed.

## Training and validation

Both networks warm-start from their existing weights. Each trains independently
with AdamW, learning-rate decay, gradient clipping and validation-best retention.
Training stops after 60 epochs without a validation-loss improvement of at least
0.0001, or at the 1,500-epoch safety limit. Validation uses fixed separate scenes
and fixed conditions/seeds. Public episodes are never used for checkpoint selection.

Lite confidence minimizes its variance-calibration loss, with the existing
0.5–4 variance bounds. Normal scale learns the ground-truth displacement projected
onto the estimated direction, retaining its 0.5–2 correction bounds. The scale
metadata additionally compares incumbent and candidate **validation displacement
RMSE/MAE in meters**. These are window-level diagnostics, not full-trajectory ATE.
Inspect unaligned trajectory error as well as aligned ATE after training; a lower
component validation loss alone does not establish a trajectory improvement.

## Storage, progress, resume

The default run directory is `/tmp/viobench-<uid>/diverse_targets_ssm/`:

- `generation_logs/`: individual scene-worker logs.
- `generation_timing.json`: collector timings.
- `traces/train/`, `traces/validation/`: compact full/lite window traces.
- Trace `.json` sidecars: conditions, sensor errors, actual motion statistics and checksums.
- `initial_models/<profile>/<model>/`: original weights/checkpoints.
- `models/<profile>/<model>/`: candidate weights and detailed validation curves.
- `state.json`: per-model training completion and validation losses.

Rerun the same command to reuse completed scene shards and model checkpoints.
Training/sampling configuration is fingerprinted; use a different `--out` when
changing the dataset settings. Models that hit the epoch limit can continue with
a larger `--epochs`; models that already plateaued are skipped for the same
stopping criterion. `--reuse-traces` prevents any new GPU generation, and `--plan`
prints the configuration without generating or training.

Downloads, generated headers and HyperLux JIT builds default to local scratch
under the run directory to avoid the home quota. A fresh JIT cache can require a
one-time build. `--jit-cache` can point to an existing writable local HyperLux
cache. Do not point it at a full home cache. Raw simulator frames are temporary;
only compact traces and their metadata are retained. Local scratch is temporary
and specific to the current machine; choose `--out` on suitable persistent storage
if the run must survive its cleanup. Training retains up to 100,000 windows per
profile/split in RAM (`--max-windows`).

## Evaluate the updated targets

After training with `--publish`, run:

```bash
python -u 3_deterministic_hybrid/benchmark.py --profile lite \
  --models solution_lite measurement_confidence \
  --out /tmp/lite_confidence_diverse_benchmark

python -u 3_deterministic_hybrid/benchmark.py --profile full \
  --models 2_deterministic translation_scale \
  --out /tmp/normal_scale_diverse_benchmark
```

Each command tests its two selected models on the ten complete public episodes,
reporting unaligned mean error, unaligned ATE RMSE, Mean Sim(3) ATE and measured
peak/mean fuel. Compare with the previous results in
`lite/public_60s_comparison.json` and `public_60s_comparison.json`. Keep the same
episode hashes and metrics when assessing improvements. Initial weights remain
in the run directory for rollback or a separate old-versus-new evaluation.

## Faster collection using the existing SSM recorder

The default `--collector ssm` calls `1_generative_ssm/collect.py:collect_round`
directly, with the custom physical task specification set to capture at 20 Hz
while physics/IMU stay at 200 Hz. RGB is kept in memory instead of written and
read as PNGs. Nominal capture times start at zero, rather than the benchmark
generator's 45 ms offset; timestamps and ground truth use the actual new capture
times. It is a training-data optimization, not byte-identical regeneration of
the public episodes. Exposure augmentation operates after RGB quantization.

To switch from the previous running collector, stop that command with Ctrl+C,
then import its completed shards into the new run:

```bash
python -u 3_deterministic_hybrid/train_diverse.py --collector ssm \
  --reuse-from /tmp/viobench-94445/diverse_targets \
  --generation-workers 2 --epochs 1500 --epoch-patience 60 --publish
```

Completed old shards are checksum-verified and reused with their original
provenance; missing scenes use the new collector. In-progress scenes are not
imported. Dataset settings, scene splits and baseline hashes must match. The fast
path uses more host RAM for batched RGB; reduce generation workers or instances
if memory is tight. `--collector benchmark` retains the previous PNG-based path.

## Collection/training overlap

Streaming is enabled by default (`--stream`; disable with `--no-stream`). The
complete, fixed validation set is collected first. An isolated producer then
collects training scenes on the GPU while the parent trains the two small
networks on CPU. After at least two completed training scenes (`--stream-min-scenes`),
a new snapshot of completed shards triggers a 25-epoch warm-start chunk
(`--stream-epochs`). Each snapshot mixes all available old and new training scenes.
Only atomic NPZ+JSON pairs are consumed. Validation scenes remain unchanged.

Early stopping is disabled during these warm-up chunks, and active weights are
not published. Checkpoints and chunk metrics are saved in `models/` and
`stream_state.json`; producer output is in `stream_generation.log` and per-scene
logs. Each chunk warm-starts weights and resets optimizer state. Once collection
finishes, both models receive a final fit on the complete fixed dataset with
normal learning-rate scheduling, best-checkpoint retention and early stopping.
Only after those fits does `--publish` update active weights. Interrupting the
parent also stops its owned producer/collector processes; completed shards and
saved checkpoints remain reusable.
