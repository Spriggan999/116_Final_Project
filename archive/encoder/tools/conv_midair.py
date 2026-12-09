"""MidAir (Fonder & Van Droogenbroeck, CVPR-W 2019; CC BY-NC-SA 4.0) -> enc shards, one trajectory per call.
  python conv_midair.py COND_DIR TRAJ OUT [--period 10] [--fov 60,90] [--seed 0] [--check]
COND_DIR = .../MidAir/Kite_training/sunny (holds sensor_records.zip and <modality>/<TRAJ>/frames.zip), TRAJ = trajectory_0000.
Source: 1024x1024 pinhole, 90 deg, 25 Hz; depth PNG = float16 bits, EUCLIDEAN RANGE along the ray in metres (65504 = sky);
ground truth 100 Hz (camera frame k = sample 4 k), position NED world, attitude quaternion wxyz body -> world, camera
x right / y down / z forward = body y / z / x.  (All checked photometrically: see PROGRESS / FORMAT.md.)
Each clip = 5 consecutive frames resampled to a 320x240 pinhole with a per-clip FOV in [60, 90] deg: RGB = mean of a 4x4
sub-sample grid (bilinear taps), labels (z-depth, normals, class) = nearest source pixel at the pixel centre.
Flow is not stored: the loader derives rigid flow from depth + pose (static scene)."""
import argparse, io, json, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S
import h5py

CLASSES = {0: 'sky', 1: 'animals', 2: 'trees', 3: 'dirt ground', 4: 'ground vegetation', 5: 'rocky ground', 6: 'boulders', 7: 'empty',
           8: 'water plane', 9: 'man-made construction', 10: 'road', 11: 'train track', 12: 'road sign', 13: 'other man-made objects'}
R_BC = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float64)      # camera axes (x right, y down, z fwd) in the body frame (x fwd, y right, z down)
W0 = 1024; F0 = W0 / 2.0; C0 = W0 / 2.0 - 0.5
W, H = 320, 240


def quat_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def member(z, k, ext):
    return np.frombuffer(z.read(f'{k:06d}.{ext}'), np.uint8)


def main():
    p = argparse.ArgumentParser(); p.add_argument('cond'); p.add_argument('traj'); p.add_argument('out')
    p.add_argument('--period', type=int, default=10); p.add_argument('--fov', default='60,90'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--source', default='midair'); p.add_argument('--max-clips', type=int, default=0); p.add_argument('--work', default='/var/tmp/realism-94445/enc/data/midair_work')
    p.add_argument('--no-normals', action='store_true')
    a = p.parse_args()
    cond = Path(a.cond); env, weather = cond.parent.name, cond.name
    work = Path(a.work) / f'{env}-{weather}'; work.mkdir(parents=True, exist_ok=True)
    h5 = work / 'sensor_records.hdf5'
    if not h5.exists():
        try:
            with zipfile.ZipFile(cond / 'sensor_records.zip') as z:
                z.extract('sensor_records.hdf5', work)
        except zipfile.BadZipFile:      # the sunny archive has 0.5 MB of extra bytes in front; unzip compensates and verifies the CRC
            import subprocess
            subprocess.run(['unzip', '-o', '-q', str(cond / 'sensor_records.zip'), '-d', str(work)])
            assert h5.exists()
    gt = h5py.File(h5, 'r')[a.traj]['groundtruth']
    pos, att = gt['position'][:], gt['attitude'][:]
    zc = zipfile.ZipFile(cond / 'color_left' / a.traj / 'frames.zip'); zd = zipfile.ZipFile(cond / 'depth' / a.traj / 'frames.zip')
    zs = zipfile.ZipFile(cond / 'segmentation' / a.traj / 'frames.zip')
    zn = None if a.no_normals else zipfile.ZipFile(cond / 'normals' / a.traj / 'frames.zip')
    n_frames = min(len(zc.namelist()), len(zd.namelist()), len(zs.namelist()), (len(pos) - 1) // 4 + 1)
    # salvaged (truncated) archives hold only part of the frames, not always a contiguous prefix (entries are not stored strictly
    # in order): use only clips whose 5 frames exist in every modality
    have = None
    for z in (zc, zd, zs) + ((zn,) if zn is not None else ()):
        ks = {int(nm.split('.')[0]) for nm in z.namelist() if nm.split('.')[0].isdigit()}
        have = ks if have is None else have & ks
    n_frames = min(n_frames, max(have) + 1)
    rng = np.random.default_rng([a.seed, int(a.traj[-4:])])
    lo, hi = (float(v) for v in a.fov.split(','))
    scene = f'midair-{env}-{weather}'; flight = f'{scene}-{a.traj[-4:]}'
    writer = S.ShardWriter(a.out, f'{a.source}-{flight}', 64); pool = ThreadPoolExecutor(8)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    t0 = time.time(); n = 0; stats = []
    starts = [f0 for f0 in range(2, n_frames - 5, a.period) if all(k in have for k in range(f0, f0 + 5))]
    if a.max_clips:
        starts = starts[:a.max_clips]

    def load(k):
        rgb = cv2.imdecode(member(zc, k, 'JPEG'), cv2.IMREAD_COLOR)[..., ::-1]
        rng_ = cv2.imdecode(member(zd, k, 'PNG'), cv2.IMREAD_UNCHANGED).view(np.float16).astype(np.float32)
        seg = cv2.imdecode(member(zs, k, 'PNG'), cv2.IMREAD_UNCHANGED)
        nrm = cv2.imdecode(member(zn, k, 'PNG'), cv2.IMREAD_UNCHANGED) if zn is not None else None
        return rgb, rng_, seg, nrm

    for f0 in starts:
        fov = float(rng.uniform(lo, hi)); f = W / (2 * np.tan(np.radians(fov) / 2)); s = F0 / f
        K = [f, f, W / 2 - 0.5, H / 2 - 0.5]
        xs = (uu - K[2]) * s + C0; ys = (vv - K[3]) * s + C0                                   # source coordinates of the target pixel centres
        xi = np.clip(np.rint(xs), 0, W0 - 1).astype(np.int64); yi = np.clip(np.rint(ys), 0, W0 - 1).astype(np.int64)
        ray = np.sqrt(1 + ((xi - C0) / F0) ** 2 + ((yi - C0) / F0) ** 2).astype(np.float32)   # |ray| of the sampled source pixel
        arrays = dict(rgb=[], depth=[], sem=[], normals=[]); Ts = []; grav = []
        for rgb, r, seg, nrm in pool.map(load, range(f0, f0 + 5)):
            acc = np.zeros((H, W, 3), np.float32)
            rf = rgb.astype(np.float32)
            for dy in sub:
                for dx in sub:
                    acc += cv2.remap(rf, (xs + dx * s).astype(np.float32), (ys + dy * s).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            arrays['rgb'].append(np.clip(np.rint(acc / 16), 0, 255).astype(np.uint8))
            rr = r[yi, xi]; z = rr / ray; z[rr > 60000] = 0
            arrays['depth'].append(z.astype(np.float32)); arrays['sem'].append(seg[yi, xi].astype(np.uint16))
            if nrm is not None:
                arrays['normals'].append(nrm[np.clip(yi // (W0 // nrm.shape[0]), 0, nrm.shape[0] - 1), np.clip(xi // (W0 // nrm.shape[1]), 0, nrm.shape[1] - 1)][..., :3])   # normal maps are 512x512
        for j in range(5):
            T = np.eye(4); T[:3, :3] = quat_R(att[4 * (f0 + j)]) @ R_BC; T[:3, 3] = pos[4 * (f0 + j)]
            Ts.append(T); grav.append((T[:3, :3].T @ np.array([0, 0, 1.0])).tolist())               # NED: gravity = +z world
        if zn is not None:
            for j in range(5):
                arrays['normals'][j] = finish_normals(arrays['normals'][j], Ts[j], K, uu, vv)
        else:
            del arrays['normals']
        z0 = arrays['depth'][0]; flow, st = S.flow_from_depth(z0, K, K, np.linalg.inv(Ts[1]) @ Ts[0], arrays['depth'][1])
        ok = st == S.FLOW_VALID
        rec = dict(source=a.source, domain='forest', scene=scene, flight=flight, frame0=int(f0), n=5, size=[W, H], K=[K] * 5, dt=0.04, fov=fov,
                   T_w_c=[T[:3].reshape(-1).tolist() for T in Ts], gravity=grav,
                   avail=dict(depth=1, normals=int(zn is not None), flow=0, fstat=0, sem=1, inst=0, pose=1, gravity=1, metric=1), grey=0, static=1,
                   flow_src='derived', sem_names={str(k): v for k, v in CLASSES.items()}, sem_taxonomy='midair',
                   stats=dict(flow_med=float(np.median(np.linalg.norm(flow[ok], axis=-1))) if ok.any() else 0.0, valid_frac=float(ok.mean()),
                              depth_med=float(np.median(z0[z0 > 0])) if (z0 > 0).any() else 0.0),
                   gen=dict(env=env, weather=weather, traj=a.traj, resample='aa4-bilinear rgb, nearest labels'))
        writer.add(rec, arrays, pool); n += 1
    paths = writer.close()
    print(f'[{flight}] {n} clips from {n_frames} frames in {len(paths)} shards ({time.time() - t0:.0f}s)', flush=True)


def finish_normals(px, T_wc, K, uu, vv):
    """PNG (BGR as read by OpenCV) -> unit normals in OUR camera frame, oriented towards the camera. Convention: see NORMALS below."""
    n = px[..., ::-1].astype(np.float32) / 127.5 - 1.0                      # RGB -> xyz in [-1, 1]
    n = NORMALS(n, T_wc)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    rays = np.stack([(uu - K[2]) / K[0], (vv - K[3]) / K[1], np.ones_like(uu)], -1)
    return np.where((n * rays).sum(-1, keepdims=True) > 0, -n, n).astype(np.float32)


def NORMALS(n, T_wc):
    """MidAir normal maps (512x512 PNG, n = RGB / 127.5 - 1) are in a camera-fixed left-handed frame: x right, y UP, z as ours.
    Fitted against depth-derived normals on 6 frames of Kite sunny 0000 (orthogonal Procrustes: diag(1, -1, 1) each time)."""
    return n * np.array([1.0, -1.0, 1.0], np.float32)


if __name__ == '__main__':
    main()
