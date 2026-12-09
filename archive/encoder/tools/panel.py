"""enc/tools/panel.py (encdata): sample panels from the loader. panel.py INDEX OUT.png [--split train] [--rows 2] [--gap 1]
columns: img0 | img1 | flow (hue = direction, saturation = magnitude / 8 px) | flow status | 1/depth | normals | semantic | instance"""
import sys, argparse
import numpy as np, cv2, torch
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import dataset as D

PAL = np.array([[150, 110, 70], [200, 200, 200], [240, 240, 160], [110, 80, 50], [120, 180, 255], [90, 50, 20], [30, 150, 40], [120, 120, 120],
                [255, 140, 0], [200, 160, 90], [200, 60, 60], [150, 90, 160], [60, 200, 200], [70, 70, 160], [255, 0, 255], [255, 255, 0],
                [255, 255, 255], [0, 110, 200], [230, 150, 200], [0, 60, 255], [60, 60, 60]], np.uint8)
STAT = np.array([[255, 255, 255], [0, 0, 0], [255, 0, 255], [0, 0, 255], [255, 140, 0]], np.uint8)   # VALID white, MISS black, BEHIND magenta, OOF blue, OCC orange


def flow_rgb(f, scale=8.0):
    mag = np.linalg.norm(f, axis=-1); ang = np.arctan2(f[..., 1], f[..., 0])
    hsv = np.stack([(ang + np.pi) / (2 * np.pi) * 179, np.clip(mag / scale, 0, 1) * 255, np.full(mag.shape, 255)], -1).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def sample_row(b):
    """one loader item (unbatched dict) -> RGB uint8 row image"""
    H, W = b['img0'].shape[1:]
    im = lambda t: (t.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    tiles = [im(b['img0']), im(b['img1'])]
    av = dict(zip(D.AVAIL, b['avail'].tolist()))
    grey = np.full((H, W, 3), 40, np.uint8)
    st = b['fstat'].numpy()
    tiles.append(flow_rgb(b['flow'].numpy().transpose(1, 2, 0)) if av['flow'] else grey)
    tiles.append(STAT[np.clip(st, 0, 4)] if av['fstat'] else grey)
    d = b['depth'][0].numpy()
    if av['depth']:
        inv = np.where(d > 0, 1.0 / np.maximum(d, 1e-3), 0); inv = np.clip(inv / max(np.percentile(inv, 99), 1e-6), 0, 1)
        t = cv2.cvtColor(cv2.applyColorMap((inv * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB); t[d <= 0] = 0
        tiles.append(t)
    else:
        tiles.append(grey)
    n = b['normals'].numpy().transpose(1, 2, 0)
    tiles.append(((n * 0.5 + 0.5) * 255 * b['normals_valid'].numpy()[..., None]).astype(np.uint8) if av['normals'] else grey)
    s = b['sem'].numpy()
    tiles.append(np.where((s < len(PAL))[..., None], PAL[np.clip(s, 0, len(PAL) - 1)], 0).astype(np.uint8) if av['sem'] else grey)
    i = b['inst'].numpy()
    tiles.append((np.stack([(i * 97) % 255, (i * 57 + 80) % 255, (i * 173 + 30) % 255], -1) * (i > 0)[..., None]).astype(np.uint8) if av['inst'] else grey)
    row = np.concatenate(tiles, 1)
    cv2.putText(row, f"{D.DOMAINS[b['domain']]} gap {b['gap']} {b['scene'][:28]}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    return row


def legend(width):
    img = np.zeros((16, width, 3), np.uint8); x = 2
    for k, name in enumerate(D.CLASSES):
        cv2.rectangle(img, (x, 2), (x + 10, 13), tuple(int(v) for v in PAL[k]), -1)
        cv2.putText(img, name, (x + 13, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1); x += 22 + 6 * len(name)
    return img


def make_panel(index, split='train', rows_per_source=2, gap=None, aug='none', seed=0, size=(240, 320), sources=None):
    ds = D.EncDataset(index, split, gaps=(gap,) if gap else (1, 2, 4), aug=aug, size=size, seed=seed, sources=sources, crop_scale=(1.0, 1.5) if aug != 'none' else (1.0, 1.0), grey_p=0.25 if aug != 'none' else 0.0)
    rng = np.random.default_rng(seed); rows = []
    src = np.array([ds.entries[ci]['source'] for ci, _, _ in ds.items])
    for s in sorted(set(src)):
        for i in rng.choice(np.flatnonzero(src == s), rows_per_source, replace=False):
            rows.append(sample_row(ds[int(i)]))
    img = np.concatenate(rows, 0)
    return np.concatenate([img, legend(img.shape[1])], 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('index'); ap.add_argument('out'); ap.add_argument('--split', default='train'); ap.add_argument('--rows', type=int, default=2)
    ap.add_argument('--gap', type=int, default=0); ap.add_argument('--aug', default='none'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); torch.set_num_threads(2)
    img = make_panel(a.index, a.split, a.rows, a.gap or None, a.aug, a.seed)
    cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); print(a.out, img.shape)
