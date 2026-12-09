"""drlib: load compact C outputs (ev.py EV_CK npz) + feed data for offline wrapper-level DR/handover simulation."""
import os, json, re, hashlib, importlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
EST = Path('/var/tmp/realism-94445/drstart/est'); BIN = Path('/tmp/learned-94445/bin')
_feed_cache = {}

def q2m(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R

def feed(f):
    f = Path(f)
    if f in _feed_cache: return _feed_cache[f]
    n = int((f / 'shape.txt').read_text().split()[0])
    gt = np.fromfile(f / 'gt.f64').reshape(n, 7); ft = np.fromfile(f / 'frame_times.f64'); imu = np.fromfile(f / 'imu.f64').reshape(-1, 7)
    cfg = (f / 'config.json').read_text(); T = np.array([float(v) for v in re.findall(r'-?[\d.]+(?:[eE][-+]?\d+)?', cfg[cfg.index('T_cam_imu'):])[:16]]).reshape(4, 4)
    _feed_cache[f] = (gt, ft, imu, T[:3, :3].copy(), T[:3, 3].copy())
    return _feed_cache[f]

def rebased_gt(gt, skip):
    R0 = q2m(gt[skip, 3:]); p = (gt[skip:, :3] - gt[skip, :3]) @ R0
    R = np.einsum('ji,njk->nik', R0, q2m(gt[skip:, 3:]))
    return p, R

def imu_rows(ft, imu, skip, nfr):
    """list of IMU row blocks per frame k (relative index) as host_run delivers them."""
    t = imu[:, 0]; prev = ft[skip - 1] if skip > 0 else -np.inf
    out = []; ws = np.searchsorted(t, prev + 1e-6, side='right')
    for k in range(skip, skip + nfr):
        we = np.searchsorted(t, ft[k] + 1e-6, side='right'); out.append(imu[ws:we]); ws = we
    return out

def bindir(b):
    p = Path(b) if '/' in b else BIN / b
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12]

def runs(suite, binname, phase):
    os.environ['RF_PHASE'] = str(phase)
    import ev; importlib.reload(ev)
    d = EST / bindir(binname); out = []
    for g, rec, f, skip in ev.suite(suite):
        tag = f'{f.parent.name}__{f.name}' + (f'__s{skip}' if skip else '')
        z = np.load(d / f'{tag}.npz'); un = json.loads((d / f'{tag}.json').read_text())['unaligned']
        out.append(dict(group=g, rec=rec, feed=f, skip=skip, h=z['h'].astype(np.float64), s1=z['s1'], s2=float(z['s2']), N=int(z['n']), un=un))
    return out
