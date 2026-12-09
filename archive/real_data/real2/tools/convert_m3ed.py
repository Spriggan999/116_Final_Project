"""Convert an M3ED Falcon (UAV) sequence into green host-replay feeds, reading only the needed image chunks of the remote
data.h5 (HTTP range requests, 3 persistent connections; nothing big is stored).
    python -u -I convert_m3ed.py SEQ (e.g. falcon_forest_into_forest_1) [--max-seconds 120] [--min-seconds 26] [--feeds DIR]
- OVC left (AR0144 global shutter, 1280x800, 25 Hz, radtan) undistorted to a 640x480 pinhole (largest centred rectangle without
  black borders; principal point centred). 25 Hz -> 20 Hz by nearest frame (timing error <= 20 ms, reported).
- IMU VN100 400 Hz -> 200 Hz by 5 ms box averages on the ABI slots. Body = IMU frame.
- GT = M3ED pose_gt.h5 (LiDAR-inertial Faster-LIO, 10 Hz, prophesee-left camera poses Cn_T_C0), turned into IMU poses."""
import argparse, http.client, importlib.util, io, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import numpy as np, cv2
sys.path.insert(0, '/var/tmp/realism-94445/real2/pylib'); sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench')
sys.path.insert(0, '/var/tmp/realism-94445/real2/tools')
import h5py
from viobench.tools.abi.config import make_config
from viobench.tools.datasets.episode import Episode, FrameSequence
from viobench.tools.datasets.regularize import regularize
from viobench.tools.geometry import matrix_to_quaternion, quaternion_to_matrix, rotation_vectors
from feedg8 import write_feed_g8
spec = importlib.util.spec_from_file_location('rz', '/var/tmp/realism-94445/real2/tools/rzhttp.py'); rz = importlib.util.module_from_spec(spec); spec.loader.exec_module(rz)

ap = argparse.ArgumentParser(); ap.add_argument('seq'); ap.add_argument('--max-seconds', type=float, default=120.0)
ap.add_argument('--min-seconds', type=float, default=26.0); ap.add_argument('--feeds', default='/var/tmp/realism-94445/real2/feeds/all')
ap.add_argument('--only', type=int, default=-1, help='only this episode index')
a = ap.parse_args()
B = 'https://m3ed-dist.s3.us-west-2.amazonaws.com/processed'
seq = a.seq; short = seq.replace('falcon_', '')
rz.HttpFile.BLOCK = 1 << 20; rz.HttpFile.NCACHE = 512
hf = rz.HttpFile(f'{B}/{seq}/{seq}_data.h5'); f = h5py.File(hf, 'r')
gtf = h5py.File(io.BytesIO(urllib.request.urlopen(f'{B}/{seq}/{seq}_pose_gt.h5', timeout=120).read()), 'r')

ts = f['ovc/ts'][:] * 1e-6
imu_t = f['ovc/imu/ts'][:] * 1e-6; acc = f['ovc/imu/accel'][:]; gyr = f['ovc/imu/omega'][:]
ok = np.isfinite(acc).all(1) & np.isfinite(gyr).all(1) & np.isfinite(imu_t)
n_nan = int((~ok).sum()); imu_t, acc, gyr = imu_t[ok], acc[ok], gyr[ok]
cal = {k: f['ovc/left/calib'][k][()] for k in f['ovc/left/calib'].keys()}
T_pl_cam = np.array(f['ovc/left/calib/T_to_prophesee_left'][()]); T_pl_imu = np.array(f['ovc/imu/calib/T_to_prophesee_left'][()])
T_BS = np.linalg.inv(T_pl_imu) @ T_pl_cam                                        # camera -> IMU (body)
K0 = np.array([[cal['intrinsics'][0], 0, cal['intrinsics'][2]], [0, cal['intrinsics'][1], cal['intrinsics'][3]], [0, 0, 1]]); D = np.array(cal['distortion_coeffs'], float)
W0, H0 = (int(x) for x in cal['resolution'])
# largest centred pinhole window without black borders
n = 400; border = np.concatenate([np.stack([np.zeros(n), np.linspace(0, H0 - 1, n)], 1), np.stack([np.full(n, W0 - 1), np.linspace(0, H0 - 1, n)], 1),
                                  np.stack([np.linspace(0, W0 - 1, n), np.zeros(n)], 1), np.stack([np.linspace(0, W0 - 1, n), np.full(n, H0 - 1)], 1)])
u = cv2.undistortPoints(border.reshape(-1, 1, 2).astype(np.float64), K0, D).reshape(-1, 2)
xl, xr = -u[:n, 0].max(), u[n:2 * n, 0].min(); yt, yb = -u[2 * n:3 * n, 1].max(), u[3 * n:, 1].min()
hw, hh = 0.5 * (xl + xr), 0.5 * (yt + yb)
W, H = 640, 480; fo = max(W / (xl + xr), H / (yt + yb))          # no black border; the off-centre source keeps an off-centre principal point
cxo = xl * fo - 0.5 * ((xl + xr) * fo - W) - 0.5; cyo = yt * fo - 0.5 * ((yt + yb) * fo - H) - 0.5
K1 = np.array([[fo, 0, cxo], [0, fo, cyo], [0, 0, 1]])
mapx, mapy = cv2.initUndistortRectifyMap(K0, D, None, K1, (W, H), cv2.CV_32FC1)
hfov = float(np.degrees(2 * np.arctan(W / 2 / fo)))

Cn_T_C0 = gtf['Cn_T_C0'][:]; gts = gtf['ts'][:] * 1e-6
T_w_b = np.linalg.inv(Cn_T_C0) @ T_pl_imu                                         # C0 = world; body = IMU
q = matrix_to_quaternion(T_w_b[:, :3, :3]); gt = np.column_stack([gts, T_w_b[:, :3, 3], q])
gm = np.linalg.norm(acc, axis=1)
Rg = T_w_b[:, :3, :3]; dtg = np.diff(gts); wg = rotation_vectors(np.einsum('nji,njk->nik', Rg[:-1], Rg[1:])) / dtg[:, None]; tw = gts[:-1] + dtg / 2
k = 40; gy = np.stack([np.convolve(gyr[:, j], np.ones(k) / k, 'same') for j in range(3)], 1)
lags = np.arange(-0.1, 0.1001, 0.005)
errs = [np.sqrt(np.mean((np.stack([np.interp(tw + L, imu_t, gy[:, j]) for j in range(3)], 1) - wg) ** 2)) for L in lags]
print(f'{seq}: frames {len(ts)} ({1 / np.median(np.diff(ts)):.1f} Hz, gaps>60ms {int(np.sum(np.diff(ts) > 0.06))}), imu {1 / np.median(np.diff(imu_t)):.0f} Hz '
      f'|a| median {np.median(gm):.2f} max {gm.max():.1f}, |w| max {np.abs(gyr).max():.2f}; GT {len(gts)} poses {1 / np.median(dtg):.1f} Hz; '
      f'gyro-vs-GT rms {min(errs):.3f} rad/s at lag {lags[int(np.argmin(errs))] * 1e3:+.0f} ms (at 0: {errs[len(lags) // 2]:.3f}); hfov {hfov:.1f} f {fo:.1f} cx {cxo:.1f} cy {cyo:.1f}; IMU NaN rows dropped {n_nan}', flush=True)

dset = f['ovc/left/data']; dsid = dset.id
u_ = urlparse(hf.url); local = threading.local()


def get(a_, b_):
    for attempt in range(12):
        try:
            if getattr(local, 'c', None) is None: local.c = http.client.HTTPSConnection(u_.netloc, timeout=120)
            local.c.request('GET', u_.path + ('?' + u_.query if u_.query else ''), headers={'Range': f'bytes={a_}-{b_ - 1}'})
            r = local.c.getresponse(); d = r.read()
            if r.status == 206 and len(d) == b_ - a_: return d
            print('bad', r.status, flush=True); local.c = None
            if r.status in (429, 503): time.sleep(20 * (attempt + 1))
        except Exception as e:
            print('retry', attempt, e, flush=True); local.c = None
        time.sleep(2 * (attempt + 1))
    raise RuntimeError('range failed')


mem = h5py.File(io.BytesIO(), 'w')
dec_lock = threading.Lock()


def decode(raw, mask):
    with dec_lock:
        d = mem.require_dataset('x', shape=(1, H0, W0, 1), dtype=np.uint8, chunks=(1, H0, W0, 1), compression='lzf')
        d.id.write_direct_chunk((0, 0, 0, 0), raw, mask)
        img = d[0, :, :, 0]
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def fetch(idx):
    ci = dsid.get_chunk_info_by_coord((int(idx), 0, 0, 0))
    return decode(get(ci.byte_offset, ci.byte_offset + ci.size), ci.filter_mask)


def boxavg(slots, dt=0.005):
    X = np.column_stack([acc, gyr]); C = np.concatenate([np.zeros((1, 6)), np.cumsum(0.5 * (X[1:] + X[:-1]) * np.diff(imu_t)[:, None], 0)])
    hi = np.stack([np.interp(slots, imu_t, C[:, k]) for k in range(6)], 1); lo = np.stack([np.interp(slots - dt, imu_t, C[:, k]) for k in range(6)], 1)
    return np.column_stack([slots, (hi - lo) / dt])


g0 = max(gts[0], ts[0], imu_t[0]) + 0.2; g1 = min(gts[-1], ts[-1], imu_t[-1]) - 0.2
grid = np.arange(g0, g1, 0.05); n_max = int(round(a.max_seconds * 20)); cuts = []
for s0 in range(0, len(grid), n_max):
    s1 = min(len(grid), s0 + n_max)
    if s1 - s0 >= a.min_seconds * 20: cuts.append((s0, s1))
print(f'{seq}: span {g1 - g0:.1f} s -> episodes {[round((b - c) / 20, 1) for c, b in cuts]}', flush=True)
pool = ThreadPoolExecutor(3)
for e, (s0, s1) in enumerate(cuts):
    if a.only >= 0 and e != a.only: continue
    ep_name = f'm3ed-{short}-{e:02d}'
    if (Path(a.feeds) / ep_name / 'frames.g8').exists(): print('exists', ep_name); continue
    ft = grid[s0:s1]
    near = np.clip(np.searchsorted(ts, ft), 1, len(ts) - 1); near -= (ft - ts[near - 1] < ts[near] - ft); terr = ts[near] - ft
    futs = {}

    def load(kk, _near=near):
        for j in range(kk, min(len(_near), kk + 24)):
            if j not in futs: futs[j] = pool.submit(fetch, _near[j])
        img = futs.pop(kk).result()
        for j in [j for j in futs if j < kk]: futs.pop(j)
        return img
    slots = (ft[:, None] - 0.05 + 0.005 * np.arange(1, 11)[None, :]).reshape(-1)
    im = boxavg(slots); g = gt[(gt[:, 0] >= ft[0] - 0.3) & (gt[:, 0] <= ft[-1] + 0.3)]
    config = make_config(width=W, height=H, channels=1, frame_rate_hz=20.0, num_frames=len(ft), hover_seconds=0.0, T_body_camera=T_BS,
                         intrinsics=dict(fx=fo, fy=fo, cx=cxo, cy=cyo), episode_name=ep_name,
                         imu=dict(gyro_noise_std=0.0035, accel_noise_std=0.014, gyro_bias_random_walk=1e-5, accel_bias_random_walk=1e-4))
    config['camera']['horizontal_fov_degrees'] = hfov
    ep = Episode(name=ep_name, config=config, frame_times=ft, frames=FrameSequence(load, len(ft), (H, W)), imu=im, ground_truth=g, T_body_camera=T_BS,
                 meta=dict(source='M3ED (Chaney et al. 2023), Falcon UAV, OVC left', sequence=seq, segment=e, real=True, gt='Faster-LIO 10 Hz'))
    ep = regularize(ep); ep.check_consistency()
    t0 = time.time(); b0 = hf.bytes
    write_feed_g8(ep, Path(a.feeds) / ep_name)
    path_len = float(np.sum(np.linalg.norm(np.diff(g[:, 1:4], axis=0), axis=1)))
    print(f'  {ep_name}: {len(ft)} frames, path {path_len:.1f} m, mean speed {path_len / (ft[-1] - ft[0]):.2f} m/s, '
          f'frame-time error mean {np.abs(terr).mean() * 1e3:.1f} max {np.abs(terr).max() * 1e3:.1f} ms, {time.time() - t0:.0f} s', flush=True)
print('ALL DONE', seq, flush=True)
