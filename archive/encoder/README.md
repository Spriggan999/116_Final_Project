# enc: training / evaluation code (owner: encteacher)

Everything here runs with torch + numpy + cv2 only. Python: `~/.conda/envs/myenv/bin/python`, `PYTHONPATH=/var/tmp/realism-94445/enc`.

## Run
```bash
bash run_turn.sh configs/teacher-s.yaml 45              # training turns under the GPU lock, auto-resume, W&B online if logged in
python eval.py --ckpt ckpt/teacher-s-v1/best.pt --splits val,heldout --probes --baselines \
       --real /var/tmp/realism-94445/real2/feeds/sets/real2-dev --out ckpt/teacher-s-v1/report.json
python export.py --ckpt ckpt/teacher-s-v1/best.pt --feed <feed folder> --out <dir>     # flow, sigma, validity, depth, pose
```
`train.py` exit code: 0 finished, 3 turn ended (lock contended after `--max-minutes`, or `--hard-minutes`); `run_turn.sh` loops.
Any config key can be overridden on the command line: `train.py --config c.yaml train.lr=5e-4 data.batch_size=24`.

## API (stable; ask encteacher via PROGRESS for changes, do not fork)
```python
from lib.config import load_config            # cfg = load_config('configs/x.yaml', ['key=value'])  (defaults in lib/config.py)
from lib.model import build_model, register_encoder, count_params
from lib.losses import MultiTaskLoss, compute_losses
from eval import evaluate, load_model, linear_probe, probe_vs_random

model = build_model(cfg)                      # MultiTaskModel
out   = model(img1, img2, K)                  # img: float [B,3,H,W] in 0..1; K: [B,4] fx,fy,cx,cy in pixels
crit  = MultiTaskLoss(cfg)                    # learned task log-variances + class-frequency buffers (optimise its params too)
total, terms = compute_losses(batch, out, cfg, crit)             # terms: detached scalars per loss
res, panels  = evaluate(model, 'val', cfg, max_batches=20)       # {'rgb/<group>/<metric>', 'grey/<group>/<metric>', ...}
model, cfg, ck = load_model('ckpt/teacher-s-v1/best.pt')         # weights_only=True, EMA weights by default
```
Batch fields (internal names; `lib/data_iface.prepare()` maps the loader's batch to these): see the docstring of `lib/synth.py`.
`batch['avail'][name]` (bool [B]) masks every loss and metric; unlabelled samples get self-supervised warped pairs.

### Model outputs (`out[...]`, all at input resolution unless noted)
| key | shape | meaning |
|---|---|---|
| `flow`, `flows` | [B,2,H,W]; list coarse->fine | flow frame 1 -> 2 in pixels (`flows` at strides 16, 8, 8, ..., full; all in full-res px) |
| `flow_logsig` | [B,1,H,W] | log sigma (px) of a radial Laplace on the flow error (E[err] = 2 sigma) |
| `status` | [B,n_status,H,W] | flow-status logits; class 0 = VALID |
| `depth_log`, `depth_logsig` | [B,1,H,W] | metric log depth (m) and log sigma of its Laplace error |
| `depth_rel` | [B,1,H,W] | log depth up to a per-image offset (scale-invariant head) |
| `normals` | [B,3,H,W] | unit, camera frame |
| `sem`, `sky`, `kp` | [B,C,H,W], [B,1,H,W] x2 | semantic logits, sky logit, keypoint-repeatability logit |
| `inst_center`, `inst_offset` | [B,1,H,W], [B,2,H,W] | centre heatmap logit, offset to the instance centre (px) |
| `pose_rot`, `pose_dir`, `pose_logscale`, `pose_logsig` | [B,3],[B,3],[B],[B,3] | axis-angle of T_c1_c2, unit t, log\|t\|, log sigmas (rot rad, dir chord, log scale) |
| `gravity` | [B,3] | unit gravity direction, camera frame |
| `feats1`, `feats2` | 4 maps each | encoder pyramid (strides 4, 8, 16, 32): distillation targets |
| `emb_px1/2`, `emb_img1/2` | [B,128,H/8,W/8], [B,D] | contrastive projections (training only) |

### Plugging in a student encoder
```python
# enc/student/my_encoders.py
from lib.model import register_encoder
@register_encoder('tiny_dw')
def tiny_dw(cfg):
    return MyNet(cfg.encoder)          # .channels = [c4, c8, c16, c32];  forward(x) -> [f4, f8, f16, f32]
```
The input `x` is `(img - 0.45) / 0.225`, 3 channels, H x W. A green-only or learned-colour-mix student takes the channels it
wants inside its own `forward` (e.g. `x[:, 1:2]`). The pyramid must have 4 levels at strides 4/8/16/32 of the input
(a student working on a 160x120 image can downsample inside and still return those strides).
Config: `encoder: {name: tiny_dw, module: student.my_encoders, ...}` (`module` is imported before the lookup).
Head sizes are set by `model:` keys (`dec_dim, head_dim, attn_dim, corr8_dim, corr4_dim, flow_hid, pose_dim, iters8, iters4`).

### Distillation (feature + output) from a frozen teacher
```yaml
group: student
distill: {teacher_ckpt: ckpt/teacher-m-v1/best.pt, feat_levels: [1, 2, 3], outputs: [flow, depth_log, normals, sem, flow_logsig, depth_logsig]}
loss: {w: {distill_feat: 1.0, distill_out: 1.0}}
```
`train.py` loads the teacher (`weights_only=True`, frozen, EMA weights), runs it on the same augmented batch and passes its
outputs to `compute_losses(..., teacher_out=...)`. Feature term: 1 - cosine between a learned 1x1 adapter of the student level
and the teacher level (student and teacher levels may differ in width and size). Output term: L1 (flow, depth, sigmas),
1 - cosine (normals), KL (semantic logits). The supervised multi-task losses stay on unless their weights are set to 0.

## Files
`lib/model.py` model + encoder registry · `lib/losses.py` losses · `lib/metrics.py` Evaluator, calibration, collapse ·
`lib/viz.py` panels · `lib/augment.py` GPU augmentation · `lib/synth.py` synthetic stand-in data (unit tests) ·
`lib/data_iface.py`, `lib/adapter.py` bridge to encdata's `lib/dataset.py` · `train.py` · `eval.py` · `export.py` · `configs/`.

## Checkpoints
`ckpt/<name>/last.pt` (resume) and `best.pt` (lowest validation score): plain tensors/dicts, keys `model, ema, crit, opt, scaler,
step, best, wandb_id, cfg, seen, rng_cpu, rng_cuda, params`. `val_log.jsonl` has every validation; `panel_latest.jpg` the last panel.
