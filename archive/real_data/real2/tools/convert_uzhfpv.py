"""Convert a UZH-FPV Snapdragon sequence (left camera, 500 Hz IMU, Leica-based 6-DoF GT) into viobench episodes.
    python -I convert_uzhfpv.py SEQ_DIR CAMCHAIN.yaml IMU.yaml OUT_DIR [--prefix uzh] [--max-seconds 120] [--min-seconds 26]
SEQ_DIR = left_images.txt, imu.txt, groundtruth.txt, img/image_0_*.png (uzh_fetch.py output).
- Equidistant fisheye -> 640x480 pinhole with the same focal length (hfov ~98 deg), principal point centred.
- Camera time shifted by Kalibr's timeshift_cam_imu (t_imu = t_cam + shift).
- 30 Hz -> 20 Hz: each 20 Hz slot takes the nearest camera frame (timing error <= ~17 ms, reported).
- 500 Hz IMU -> 200 Hz by 5 ms box averages (anti-aliased) on exactly the slots viobench's ABI uses.
- GT (IMU pose in the Leica world, 500 Hz) cropped to the episode; body = IMU frame; T_body_camera = inv(T_cam_imu)."""
import argparse, sys
from pathlib import Path
import numpy as np, cv2, yaml
sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench')
from viobench.tools.abi.config import make_config
from viobench.tools.datasets.episode import Episode, FrameSequence
from viobench.tools.datasets.regularize import regularize
from viobench.tools.datasets.storage import write_episode
sys.path.insert(0, '/var/tmp/realism-94445/real2/tools'); from feedg8 import write_feed_g8
from viobench.tools.geometry import quaternion_to_matrix, rotation_vectors

ap = argparse.ArgumentParser(); ap.add_argument('seq'); ap.add_argument('camchain'); ap.add_argument('imuyaml'); ap.add_argument('out')
ap.add_argument('--prefix', default='uzh'); ap.add_argument('--max-seconds', type=float, default=120.0); ap.add_argument('--min-seconds', type=float, default=26.0)
ap.add_argument('--gt-clock', default='cam', choices=['cam', 'imu'], help='UZH-FPV GT stamps are in the camera clock (gyro-vs-GT lag = timeshift); cam = shift them like the images')
ap.add_argument('--zip', action='store_true', help='also write the episode zip into OUT_DIR')
ap.add_argument('--feeds', default='/var/tmp/realism-94445/real2/feeds/all')
a = ap.parse_args()
seq = Path(a.seq); name = seq.name
cc = yaml.safe_load(Path(a.camchain).read_text())['cam0']; iy = yaml.safe_load(Path(a.imuyaml).read_text())
iy = iy.get('imu0', iy)
fu, fv, cu, cv = cc['intrinsics']; D = np.array(cc['distortion_coeffs'], float); shift = float(cc['timeshift_cam_imu'])
T_cam_imu = np.array(cc['T_cam_imu'], float); T_BS = np.linalg.inv(T_cam_imu)
W, H = 640, 480; f = 0.5 * (fu + fv)
K0 = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]]); K1 = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
mapx, mapy = cv2.fisheye.initUndistortRectifyMap(K0, D, np.eye(3), K1, (W, H), cv2.CV_32FC1)
hfov = float(np.degrees(2 * np.arctan(W / 2 / f)))

li = [l.split() for l in (seq / 'left_images.txt').read_text().splitlines() if l and not l.startswith('#')]
cam_t = np.array([float(x[1]) for x in li]) + shift; cam_f = [seq / x[2] for x in li]
order = np.argsort(cam_t); cam_t = cam_t[order]; cam_f = [cam_f[i] for i in order]
imu_raw = np.loadtxt(seq / 'imu.txt', comments='#')          # id t gx gy gz ax ay az
gt_raw = np.loadtxt(seq / 'groundtruth.txt', comments='#')   # t x y z qx qy qz qw
t0 = min(cam_t[0], imu_raw[0, 1])
cam_t = cam_t - t0; ti = imu_raw[:, 1] - t0; gt = gt_raw.copy(); gt[:, 0] += (shift if a.gt_clock == 'cam' else 0.0) - t0
gt[:, 4:8] /= np.linalg.norm(gt[:, 4:8], axis=1, keepdims=True)
acc, gyr = imu_raw[:, 5:8], imu_raw[:, 2:5]
sat = int(np.sum(np.abs(acc) > 0.98 * np.abs(acc).max())) if np.abs(acc).max() > 150 else 0
gsat = int(np.sum(np.abs(gyr) > 0.98 * np.abs(gyr).max())) if np.abs(gyr).max() > 34 else 0

# GT frame check: angular rate from GT vs gyro at several lags (the GT should be the IMU pose)
Rg = quaternion_to_matrix(gt[:, 4:8]); dtg = np.diff(gt[:, 0])
wg = rotation_vectors(np.einsum('nji,njk->nik', Rg[:-1], Rg[1:])) / dtg[:, None]; tw = gt[:-1, 0] + dtg / 2
lags = np.arange(-0.03, 0.0301, 0.0025)
errs = [np.sqrt(np.mean((np.stack([np.interp(tw + L, ti, gyr[:, k]) for k in range(3)], 1) - wg) ** 2)) for L in lags]
best = lags[int(np.argmin(errs))]
print(f'{name}: gyro-vs-GT rate rms {min(errs):.3f} rad/s at lag {best * 1e3:+.1f} ms (|w| mean {np.linalg.norm(wg, axis=1).mean():.2f}); '
      f'accel samples at clip {sat}, gyro at clip {gsat}; max |a| {np.abs(acc).max():.1f} |w| {np.abs(gyr).max():.1f}', flush=True)

# box-averaged IMU: running integral, averaged over each 5 ms slot
def boxavg(slots, dt=0.005):
    C = np.concatenate([np.zeros((1, 6)), np.cumsum(0.5 * (np.column_stack([acc, gyr])[1:] + np.column_stack([acc, gyr])[:-1]) * np.diff(ti)[:, None], 0)])
    hi = np.stack([np.interp(slots, ti, C[:, k]) for k in range(6)], 1); lo = np.stack([np.interp(slots - dt, ti, C[:, k]) for k in range(6)], 1)
    return np.column_stack([slots, (hi - lo) / dt])

g0, g1 = max(gt[0, 0], cam_t[0], ti[0]) + 0.2, min(gt[-1, 0], cam_t[-1], ti[-1]) - 0.2
grid = np.arange(g0, g1, 0.05)
n_max = int(round(a.max_seconds * 20)); cuts = []
for s0 in range(0, len(grid), n_max):
    s1 = min(len(grid), s0 + n_max)
    if s1 - s0 >= a.min_seconds * 20: cuts.append((s0, s1))
print(f'{name}: {len(cam_t)} frames, cam dt median {np.median(np.diff(cam_t)) * 1e3:.1f} ms, gaps>50ms {int(np.sum(np.diff(cam_t) > 0.05))}, '
      f'gt {g0:.1f}-{g1:.1f} s, hfov {hfov:.1f} -> episodes {[round((b - c) / 20, 1) for c, b in cuts]}', flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


for e, (s0, s1) in enumerate(cuts):
    ft = grid[s0:s1]
    near = np.clip(np.searchsorted(cam_t, ft), 1, len(cam_t) - 1); near -= (ft - cam_t[near - 1] < cam_t[near] - ft)
    terr = cam_t[near] - ft
    slots = (ft[:, None] - 0.05 + 0.005 * np.arange(1, 11)[None, :]).reshape(-1)
    im = boxavg(slots)
    g = gt[(gt[:, 0] >= ft[0] - 0.2) & (gt[:, 0] <= ft[-1] + 0.2)]
    files = [cam_f[i] for i in near]
    ep_name = f'{a.prefix}-{name}-{e:02d}'
    imu_cfg = dict(gyro_noise_std=iy['gyroscope_noise_density'] * np.sqrt(200), accel_noise_std=iy['accelerometer_noise_density'] * np.sqrt(200),
                   gyro_bias_random_walk=iy['gyroscope_random_walk'] / np.sqrt(200), accel_bias_random_walk=iy['accelerometer_random_walk'] / np.sqrt(200))
    config = make_config(width=W, height=H, channels=1, frame_rate_hz=20.0, num_frames=len(ft), hover_seconds=0.0, T_body_camera=T_BS,
                         intrinsics=dict(fx=f, fy=f, cx=W / 2 - 0.5, cy=H / 2 - 0.5), episode_name=ep_name, imu=imu_cfg)
    config['camera']['horizontal_fov_degrees'] = hfov
    frames = FrameSequence(lambda k, _f=files: load(_f[k]), len(files), (H, W))
    ep = Episode(name=ep_name, config=config, frame_times=ft, frames=frames, imu=im, ground_truth=g, T_body_camera=T_BS,
                 meta=dict(source='UZH-FPV drone racing dataset (UZH RPG), Snapdragon left camera', sequence=name, segment=e, undistorted=True,
                           real=True, frame_time_error_ms_mean=float(np.abs(terr).mean() * 1e3), frame_time_error_ms_max=float(np.abs(terr).max() * 1e3)))
    ep = regularize(ep); ep.check_consistency()
    p = write_episode(ep, out / f'{ep_name}.zip') if a.zip else write_feed_g8(ep, Path(a.feeds) / ep_name)
    path_len = float(np.sum(np.linalg.norm(np.diff(g[:, 1:4], axis=0), axis=1)))
    print(f'  {p.name}: {ep.num_frames} frames, path {path_len:.1f} m, mean speed {path_len / (ft[-1] - ft[0]):.2f} m/s, '
          f'frame-time error mean {np.abs(terr).mean() * 1e3:.1f} max {np.abs(terr).max() * 1e3:.1f} ms, repeated frames {int(np.sum(np.diff(near) == 0))}, '
          f'resampled windows {ep.meta["regularized"]["resampled_imu_windows"]}', flush=True)
