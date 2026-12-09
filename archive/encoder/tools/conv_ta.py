"""TartanAir v2 (theairlabcmu/tartanair2 on the Hugging Face hub) -> enc shards, one environment per call.
  python conv_ta.py ENV --source ta_wh --domain warehouse --out data/shards/main/ta_wh [--diff easy] [--single N] [--wide M] [--seed S]
Nothing is downloaded whole: the zip directories are read once, then single members (PNG files) by HTTP range requests
(<= --rps requests per second, back-off on errors).
Source: six 640x640 pinhole cube faces per camera, 90 deg, 10 Hz; image PNG (BGR), depth PNG = float32 z-depth along the face axis
(RGBA bytes), seg PNG = class id (names from TartanGround's seg_label_map.json of the same environment), pose_lcam_<face>.txt =
'tx ty tz qx qy qz qw' of that face in a NED world (camera x fwd / y right / z down).
Clips (3 consecutive frames, dt 0.1 s: median flow ~12 px per frame, so the loader offers gap 1 only) resampled to a 320x240 pinhole:
  single  one face (front / left / right / back: side faces give sideways motion), horizontal FOV 60..88 deg
  wide    five faces (front, left, right, top, bottom) stitched into FOV 100..135 deg like the task camera
RGB = mean of a 4x4 sub-sample grid (bilinear taps); labels = nearest source pixel at the pixel centre; no normals; flow is
derived by the loader from depth + pose (static scenes)."""
import argparse, json, os, struct, sys, threading, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
sys.path[:0] = ['/var/tmp/realism-94445/enc/lib', '/var/tmp/realism-94445/enc/tools']
os.environ.setdefault('HF_HOME', '/var/tmp/realism-94445/hf')
import shardio as S
import hfzip

REPO = 'theairlabcmu/tartanair2'
R_BC = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float64)     # our camera axes (x right, y down, z fwd) in the NED camera frame
W0 = 640; F0 = 320.0; C0 = 319.5
W, H = 320, 240
LABELS = Path('/var/tmp/realism-94445/enc/data/raw_ta/labels')


class Limiter:
    def __init__(self, rps):
        self.dt = 1.0 / rps; self.t = 0.0; self.lock = threading.Lock(); self.n = 0

    def wait(self):
        with self.lock:
            now = time.time(); self.t = max(self.t + self.dt, now); d = self.t - now; self.n += 1
        if d > 0:
            time.sleep(d)


class Remote:
    """one zip on the hub: directory via one ZipFile pass, members via range requests"""

    def __init__(self, path, lim):
        self.path = f'datasets/{REPO}/{path}'; self.lim = lim
        for k in range(5):
            try:
                lim.wait(); z = hfzip.open_zip(REPO, path); self.info = {i.filename: i for i in z.infolist()}; z.close(); break
            except Exception as e:  # noqa: BLE001
                print(f'directory of {path}: {type(e).__name__} {e}; retry', flush=True); time.sleep(10 * (k + 1))
        else:
            raise SystemExit(f'cannot open {path}')

    def read(self, name):
        i = self.info[name]
        for k in range(7):
            try:
                self.lim.wait()
                buf = hfzip.fs().cat_file(self.path, start=i.header_offset, end=i.header_offset + 30 + len(i.filename.encode()) + 512 + i.compress_size)
                sig, _, _, comp, _, _, _, _, _, fl, el = struct.unpack('<IHHHHHIIIHH', buf[:30])
                assert sig == 0x04034b50
                data = buf[30 + fl + el: 30 + fl + el + i.compress_size]
                out = data if comp == 0 else zlib.decompress(data, -15)
                assert zlib.crc32(out) == i.CRC
                return out
            except Exception as e:  # noqa: BLE001
                wait = min(300, 5 * 2 ** k)
                print(f'read {name}: {type(e).__name__} {str(e)[:120]}; sleeping {wait}s', flush=True); time.sleep(wait)
        raise RuntimeError(f'giving up on {name}')


def quat_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_T(row):
    T = np.eye(4); T[:3, :3] = quat_R(row[3:7]) @ R_BC; T[:3, 3] = row[:3]; return T     # T_world_cam (our camera axes)


def main():
    p = argparse.ArgumentParser(); p.add_argument('env'); p.add_argument('--source', required=True); p.add_argument('--domain', required=True)
    p.add_argument('--out', required=True); p.add_argument('--diff', default='easy'); p.add_argument('--single', type=int, default=100)
    p.add_argument('--wide', type=int, default=20); p.add_argument('--seed', type=int, default=0); p.add_argument('--rps', type=float, default=8.0)
    p.add_argument('--threads', type=int, default=8); p.add_argument('--gap', type=int, default=12, help='min frames between clip starts')
    p.add_argument('--frames', type=int, default=3, help='frames per clip (10 Hz: the loader offers gap 1 only)')
    a = p.parse_args()
    lim = Limiter(a.rps); rng = np.random.default_rng([a.seed, zlib.crc32(a.env.encode())])
    base = f'{a.env}/Data_{a.diff}'
    faces = ['front', 'left', 'right', 'back'] + (['top', 'bottom'] if a.wide else [])
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        keys = [(m, f) for f in faces for m in ('image', 'depth', 'seg')]
        Z = dict(zip(keys, ex.map(lambda k: Remote(f'{base}/{k[0]}_lcam_{k[1]}.zip', lim), keys)))
    trajs = sorted({n.split('/')[2] for n in Z[('image', 'front')].info if n.endswith('.png')})
    poses = {}
    for f in faces:
        for t in trajs:
            poses[(t, f)] = np.loadtxt(Z[('image', f)].read(f'{base}/{t}/pose_lcam_{f}.txt').decode().splitlines())
    nfr = {t: len(poses[(t, 'front')]) for t in trajs}
    print(f'[{a.env}] {len(Z)} zip directories + poses in {time.time() - t0:.0f}s; trajectories {nfr}', flush=True)
    # class names
    names = {}
    lab = LABELS / a.env / 'seg_labels.zip'
    if not lab.exists():
        try:
            lab.parent.mkdir(parents=True, exist_ok=True); lab.write_bytes(hfzip.fs().cat_file(f'datasets/theairlabcmu/TartanGround/{a.env}/seg_labels.zip'))
        except Exception:  # noqa: BLE001
            pass
    if lab.exists():
        names = {str(v): k for k, v in json.loads(zipfile.ZipFile(lab).read('seg_label_map.json'))['name_map'].items()}
    print(f'[{a.env}] {len(names)} class names', flush=True)
    # clip plan: starts spread over the trajectories in proportion to their length
    total = a.single + a.wide; plan = []
    tot_fr = sum(nfr.values())
    for t in trajs:
        k = int(round(total * nfr[t] / tot_fr)); slots = (nfr[t] - a.frames - 1) // a.gap
        k = min(k, slots)
        for sl in sorted(rng.choice(slots, k, replace=False)):
            plan.append((t, int(sl * a.gap + rng.integers(0, a.gap - a.frames))))
    kinds = np.array(['wide'] * a.wide + ['single'] * max(0, len(plan) - a.wide))[:len(plan)]; rng.shuffle(kinds)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    writer = S.ShardWriter(a.out, f'{a.source}-{a.env}-{a.diff}', 64); pool = ThreadPoolExecutor(a.threads); enc_pool = ThreadPoolExecutor(4)
    n = 0; skipped = 0
    for (t, f0), kind in zip(plan, kinds):
        if kind == 'single':
            face = str(rng.choice(['front', 'left', 'right', 'back'], p=[0.5, 0.2, 0.2, 0.1])); use = [face]; fov = float(rng.uniform(60, 88))
        else:
            face = 'front'; use = ['front', 'left', 'right', 'top', 'bottom']; fov = float(rng.uniform(100, 135))
        f = W / (2 * np.tan(np.radians(fov) / 2)); K = [f, f, W / 2 - 0.5, H / 2 - 0.5]
        Ts = [pose_T(poses[(t, face)][f0 + j]) for j in range(a.frames)]
        # rotation target camera -> each used face (constant over the clip; from the per-face pose files of frame f0)
        R_ft = {u: pose_T(poses[(t, u)][f0])[:3, :3].T @ Ts[0][:3, :3] for u in use}

        def maps(du, dv):
            rays = np.stack([(uu + du - K[2]) / f, (vv + dv - K[3]) / f, np.ones_like(uu)], -1).astype(np.float64)
            out = {}; taken = np.zeros((H, W), bool)
            for u in use:
                d = rays @ R_ft[u].T
                x, y = d[..., 0] / np.maximum(d[..., 2], 1e-9), d[..., 1] / np.maximum(d[..., 2], 1e-9)
                m = (d[..., 2] > 1e-6) & (np.abs(x) <= 1.0 + 1e-9) & (np.abs(y) <= 1.0 + 1e-9) & ~taken
                taken |= m
                out[u] = ((x * F0 + C0).astype(np.float32), (y * F0 + C0).astype(np.float32), m)
            return out

        sub_maps = [maps(dx, dy) for dy in sub for dx in sub]
        cen = maps(0.0, 0.0)
        jobs = [(m, u, j) for j in range(a.frames) for u in use for m in ('image', 'depth', 'seg')]
        suffix = {'image': '', 'depth': '_depth', 'seg': '_seg'}
        raw = dict(zip(jobs, pool.map(lambda q: Z[(q[0], q[1])].read(f'{base}/{t}/{q[0]}_lcam_{q[1]}/{f0 + q[2]:06d}_lcam_{q[1]}{suffix[q[0]]}.png'), jobs)))
        arrays = dict(rgb=[], depth=[], sem=[])
        for j in range(a.frames):
            acc = np.zeros((H, W, 3), np.float32); z = np.zeros((H, W), np.float32); sem = np.full((H, W), 65535, np.uint16)
            for u in use:
                img = cv2.imdecode(np.frombuffer(raw[('image', u, j)], np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
                for sm in sub_maps:
                    mx, my, m = sm[u]
                    if m.any():
                        acc[m] += cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[m]
                mx, my, m = cen[u]
                if m.any():
                    dz = cv2.imdecode(np.frombuffer(raw[('depth', u, j)], np.uint8), cv2.IMREAD_UNCHANGED).view(np.float32)[..., 0]
                    sg = cv2.imdecode(np.frombuffer(raw[('seg', u, j)], np.uint8), cv2.IMREAD_UNCHANGED)
                    sg = sg[..., 0] if sg.ndim == 3 else sg
                    xi = np.clip(np.rint(mx[m]), 0, W0 - 1).astype(np.int64); yi = np.clip(np.rint(my[m]), 0, W0 - 1).astype(np.int64)
                    zf = dz[yi, xi].astype(np.float64)
                    P = np.stack([(xi - C0) / F0 * zf, (yi - C0) / F0 * zf, zf], -1) @ R_ft[u]        # face frame -> target frame (R_ft^T applied to rows)
                    zt = P[:, 2]; zt[(zf > 1500) | (zf <= 0) | ~np.isfinite(zf)] = 0
                    z[m] = zt; sem[m] = sg[yi, xi]
            arrays['rgb'].append(np.clip(np.rint(acc / 16), 0, 255).astype(np.uint8)); arrays['depth'].append(z); arrays['sem'].append(sem)
        flow, st = S.flow_from_depth(arrays['depth'][0], K, K, np.linalg.inv(Ts[1]) @ Ts[0], arrays['depth'][1]); ok = st == S.FLOW_VALID
        z0 = arrays['depth'][0]
        if ok.mean() < 0.15:           # mostly sky / leaving the frame: nothing to learn from
            skipped += 1; continue
        rec = dict(source=a.source, domain=a.domain, scene=f'ta-{a.env}', flight=f'ta-{a.env}-{a.diff}-{t}', frame0=int(f0), n=a.frames, gaps=[1], size=[W, H], K=[K] * a.frames, dt=0.1, fov=fov,
                   T_w_c=[T[:3].reshape(-1).tolist() for T in Ts], gravity=[(T[:3, :3].T @ np.array([0, 0, 1.0])).tolist() for T in Ts],
                   avail=dict(depth=1, normals=0, flow=0, fstat=0, sem=int(bool(names)), inst=0, pose=1, gravity=1, metric=1), grey=0, static=1, flow_src='derived',
                   sem_names=names, sem_taxonomy='tartanair',
                   stats=dict(flow_med=float(np.median(np.linalg.norm(flow[ok], axis=-1))) if ok.any() else 0.0, valid_frac=float(ok.mean()),
                              depth_med=float(np.median(z0[z0 > 0])) if (z0 > 0).any() else 0.0),
                   gen=dict(env=a.env, diff=a.diff, traj=t, kind=kind, face=face, resample='aa4-bilinear rgb, nearest labels'))
        writer.add(rec, arrays, enc_pool); n += 1
        if n % 20 == 0:
            print(f'[{a.env}] {n}/{len(plan)} clips, {lim.n} requests, {time.time() - t0:.0f}s', flush=True)
    paths = writer.close()
    print(f'[{a.env}] DONE {n} clips ({skipped} skipped: < 15 % valid flow) in {len(paths)} shards, {lim.n} requests, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
