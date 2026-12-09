"""quick look at shards without an index: probe_panel.py 'GLOB' OUT.jpg [rows] -> rgb0 | rgb_last | depth | unified classes"""
import sys, glob
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import numpy as np, cv2, shardio as S, taxonomy as TX
paths = sorted(glob.glob(sys.argv[1])); rows = []; n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
pal = np.random.default_rng(1).integers(40, 255, (256, 3)).astype(np.uint8); pal[255] = 0; pal[254] = (255, 255, 255)
per = max(1, n // len(paths))
for p in paths:
    sh = S.Shard(p)
    for ci in np.linspace(0, len(sh.clips) - 1, per).astype(int):
        r = sh.clips[ci]; im = sh.get(ci, 'rgb', 0); d = sh.get(ci, 'depth', 0)
        sem = TX.make_lut(r['sem_names'], r['source'])[sh.get(ci, 'sem', 0)] if r['avail'].get('sem') else np.full(d.shape, 255, np.uint8)
        if (sem == TX.STAGE).any() and r['avail'].get('gravity'):
            nn, nv = sh.get(ci, 'normals', 0) if r['avail'].get('normals') else S.normals_from_depth(d, r['K'][0])
            sem = TX.resolve_stage(sem, nn, nv, np.array(r['gravity'][0], np.float32))
        dv = cv2.applyColorMap((np.clip(np.log(np.maximum(d, 0.1) / 0.3) / np.log(200), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy(); dv[d == 0] = 0
        row = np.hstack([im, sh.get(ci, 'rgb', r['n'] - 1), dv, pal[sem]])
        cv2.putText(row, f"{r['scene']} {r.get('gen', {}).get('kind', '')} fov {r['fov']:.0f}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        rows.append(row)
cv2.imwrite(sys.argv[2], np.vstack(rows[:n])[..., ::-1])
