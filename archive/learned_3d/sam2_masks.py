"""SAM 2.1 masks for SAM 3D / 4DAnything inputs (replaces GrabCut).
Code: official facebookresearch/sam2 (commit 2b90b9f, /var/tmp/realism-94445/4d/src_sam2, trimmed); weights:
facebook/sam2.1-hiera-small (Apache-2.0) in 4d/ckpt/sam2, loaded with torch.load(weights_only=True). No CUDA extension
(the optional hole-filling kernel is replaced by an OpenCV hole fill here).

    PY=/var/tmp/realism-94445/4d/venv/bin/python
    # video: one prompt (box and/or points, fractions of the frame) on frame K, propagated both ways
    $PY -I sam2_masks.py video FRAMES_DIR OUT_DIR --prompt "K:box=x0,y0,x1,y1;pos=x,y;neg=x,y" [--prompt ...] [--sheet S.jpg]
    # photos: independent images of one object, one prompt per image (same syntax, K = image index in the given order)
    $PY -I sam2_masks.py images OUT_DIR IMG1 IMG2 ... --prompt "0:box=..." --prompt "1:box=..." [--sheet S.jpg]
Writes OUT_DIR/NNNNN.png (RGBA, alpha = mask; full frame, the 3D pipelines crop around the mask themselves) and
OUT_DIR/masks.json (mask fraction, SAM 2 score per frame). Frames for `video` = JPEGs named <int>.jpg (ffmpeg -qscale:v 2).
"""
import sys, os, json, argparse
from pathlib import Path
A4D = Path('/var/tmp/realism-94445/4d')
sys.path[:0] = [str(A4D / 'src_sam2'), str(A4D / 'shim_sam2')]
import numpy as np
import torch
import cv2

_tl = torch.load
def _safe_load(*a, **kw):
    kw['weights_only'] = True
    return _tl(*a, **kw)
torch.load = _safe_load

CFG = {'small': ('configs/sam2.1/sam2.1_hiera_s.yaml', 'sam2.1_hiera_small.pt'),
       'base_plus': ('configs/sam2.1/sam2.1_hiera_b+.yaml', 'sam2.1_hiera_base_plus.pt')}


def parse_prompt(s, W, H):
    k, rest = s.split(':', 1)
    box = None; pts = []; lab = []
    for part in rest.split(';'):
        if not part.strip():
            continue
        key, val = part.split('=')
        v = [float(x) for x in val.split(',')]
        if key == 'box':
            box = np.array([v[0] * W, v[1] * H, v[2] * W, v[3] * H], np.float32)
        else:
            pts.append([v[0] * W, v[1] * H]); lab.append(1 if key == 'pos' else 0)
    return int(k), box, (np.array(pts, np.float32) if pts else None), (np.array(lab, np.int32) if lab else None)


def clean(m, min_keep=0.08, hole=0.002):
    """largest component + components >= min_keep of it (thin parts that SAM splits off), fill holes < hole * area."""
    m = m.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_keep * big]
        m = np.isin(lab, keep).astype(np.uint8)
    inv = 1 - m
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < hole * m.size and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            m[lab == i] = 1
    return m


def write(out, idx, img_bgr, m, info, k):
    cv2.imwrite(str(out / f'{idx:05d}.png'), np.dstack([img_bgr, m * 255]))
    info.append(dict(frame=idx, frac=round(float(m.mean()), 4), **k))


def sheet(out, files, path, n=8):
    files = files[:: max(1, len(files) // n)][:n]
    tiles = []
    for f in files:
        a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED); im = a[..., :3].astype(np.float32); al = a[..., 3:] / 255.0
        ov = im * (0.3 + 0.7 * al); ov[..., 2] += 60 * (al[..., 0] > 0) * 0
        cnts, _ = cv2.findContours((a[..., 3] > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ov = ov.clip(0, 255).astype(np.uint8); cv2.drawContours(ov, cnts, -1, (0, 0, 255), max(2, a.shape[1] // 300))
        s = 360 / max(a.shape[:2]); ov = cv2.resize(ov, (int(a.shape[1] * s), int(a.shape[0] * s)))
        t = np.zeros((360, 360, 3), np.uint8); t[:ov.shape[0], :ov.shape[1]] = ov; tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.concatenate(rows, 0))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['video', 'images'])
    ap.add_argument('a'); ap.add_argument('b', nargs='*')
    ap.add_argument('--prompt', action='append', required=True); ap.add_argument('--sheet')
    ap.add_argument('--model', default='small', choices=list(CFG)); ap.add_argument('--min-keep', type=float, default=0.08)
    a = ap.parse_args()
    cfg, ck = CFG[a.model]
    dev = torch.device('cuda')
    info = []
    ac = torch.autocast('cuda', dtype=torch.bfloat16)
    if a.mode == 'video':
        from sam2.build_sam import build_sam2_video_predictor
        frames, out = Path(a.a), Path(a.b[0]); out.mkdir(parents=True, exist_ok=True)
        names = sorted(frames.glob('*.jpg'), key=lambda p: int(p.stem))
        H, W = cv2.imread(str(names[0])).shape[:2]
        pred = build_sam2_video_predictor(cfg, str(A4D / 'ckpt' / 'sam2' / ck), device=dev)
        with ac:
            st = pred.init_state(video_path=str(frames), offload_video_to_cpu=True, offload_state_to_cpu=False)
            ks = []
            for p in a.prompt:
                k, box, pts, lab = parse_prompt(p, W, H); ks.append(k)
                pred.add_new_points_or_box(st, frame_idx=k, obj_id=1, points=pts, labels=lab, box=box)
            res = {}
            for rev in (False, True):
                for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=min(ks) if not rev else max(ks), reverse=rev):
                    res[fi] = (logits[0, 0] > 0).float().cpu().numpy()
        for i, p in enumerate(names):
            write(out, i, cv2.imread(str(p)), clean(res[i], a.min_keep), info, dict(src=p.name))
    else:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        out = Path(a.a); out.mkdir(parents=True, exist_ok=True)
        pred = SAM2ImagePredictor(build_sam2(cfg, str(A4D / 'ckpt' / 'sam2' / ck), device=dev))
        prompts = {}
        for i, img in enumerate(a.b):
            im = cv2.imread(img); H, W = im.shape[:2]
            for p in a.prompt:
                if int(p.split(':')[0]) == i:
                    prompts[i] = parse_prompt(p, W, H)
            k, box, pts, lab = prompts[i]
            with ac:
                pred.set_image(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ms, sc, _ = pred.predict(point_coords=pts, point_labels=lab, box=box, multimask_output=pts is None and box is None)
            j = int(np.argmax(sc))
            write(out, i, im, clean(ms[j] > 0, a.min_keep), info, dict(src=img, score=round(float(sc[j]), 3)))
    json.dump(info, open(out / 'masks.json', 'w'), indent=0)
    if a.sheet:
        sheet(out, sorted(out.glob('*.png')), a.sheet)
    print('SAM2MASKS', out, len(info), 'frames; mask frac', [d['frac'] for d in info][:16], flush=True)


if __name__ == '__main__':
    main()
