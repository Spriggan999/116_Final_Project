"""Convert EuRoC ASL sequences (cam0 + imu0 + state_groundtruth_estimate0) into viobench episodes.

    python convert_euroc.py SEQ_DIR OUT_DIR [--seconds 60] [--prefix euroc]
SEQ_DIR holds mav0/ (an unzipped EuRoC ASL zip). Each sequence is cut into non-overlapping SECONDS-long episodes inside
the ground-truth span. cam0 (752x480, radtan) is undistorted onto a 640x480 pinhole camera with the same focal length
(principal point centred), so the solution gets plain pinhole intrinsics as in the course data; frames stay grayscale.
T_body_camera = cam0 T_BS (body = IMU frame, as EuRoC's ground truth); timeline regularised by viobench.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import cv2
import yaml

sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench')
from viobench.tools.abi.config import make_config
from viobench.tools.datasets.episode import Episode, FrameSequence
from viobench.tools.datasets.regularize import regularize
from viobench.tools.datasets.storage import write_episode
sys.path.insert(0, '/var/tmp/realism-94445/real2/tools'); from feedg8 import write_feed_g8

ap = argparse.ArgumentParser(); ap.add_argument('seq'); ap.add_argument('out')
ap.add_argument('--seconds', type=float, default=60.0, help='0 = whole GT span cut into pieces of --max-seconds; remainder kept if >= --min-seconds')
ap.add_argument('--max-seconds', type=float, default=120.0); ap.add_argument('--min-seconds', type=float, default=26.0); ap.add_argument('--prefix', default='euroc')
ap.add_argument('--simframe', action='store_true', help='re-express IMU/GT in a body frame like the simulator: z up (gravity at rest), x = camera axis made horizontal')
ap.add_argument('--zip', action='store_true', help='also write the episode zip into OUT_DIR')
ap.add_argument('--feeds', default='/var/tmp/realism-94445/real2/feeds/all')
a = ap.parse_args()
seq = Path(a.seq); mav = seq / 'mav0'; name = seq.name

cam = yaml.safe_load((mav / 'cam0' / 'sensor.yaml').read_text())
fu, fv, cu, cv = cam['intrinsics']; dist = np.array(cam['distortion_coefficients'], float)
W0, H0 = cam['resolution']
T_BS = np.array(cam['T_BS']['data'], float).reshape(4, 4)
W, H = 640, 480
f = 0.5 * (fu + fv)
K0 = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]]); K1 = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
mapx, mapy = cv2.initUndistortRectifyMap(K0, dist, None, K1, (W, H), cv2.CV_32FC1)
hfov = float(np.degrees(2 * np.arctan(W / 2 / f)))

cams = np.loadtxt(mav / 'cam0' / 'data.csv', delimiter=',', dtype=str, comments='#')
cam_ns = cams[:, 0].astype(np.int64); cam_files = [mav / 'cam0' / 'data' / s.strip() for s in cams[:, 1]]
imu_raw = np.loadtxt(mav / 'imu0' / 'data.csv', delimiter=',', comments='#')          # t, w xyz, a xyz
gt_raw = np.loadtxt(mav / 'state_groundtruth_estimate0' / 'data.csv', delimiter=',', comments='#')   # t, p, q wxyz, ...
t0_ns = int(min(cam_ns[0], imu_raw[0, 0]))
to_s = lambda ns: (np.asarray(ns, np.float64) - t0_ns) * 1e-9
cam_t = to_s(cam_ns)
imu = np.column_stack([to_s(imu_raw[:, 0]), imu_raw[:, 4:7], imu_raw[:, 1:4]])            # [t, ax, ay, az, gx, gy, gz]
gt = np.column_stack([to_s(gt_raw[:, 0]), gt_raw[:, 1:4], gt_raw[:, 5:8], gt_raw[:, 4:5]])  # [t, x, y, z, qx, qy, qz, qw]
gt[:, 4:8] /= np.linalg.norm(gt[:, 4:8], axis=1, keepdims=True)                          # EuRoC rounding (MH_03)

if a.simframe:
    # body' axes in IMU coordinates: z' = up (mean accel over the first second, sensor at rest on the ground),
    # x' = camera optical axis (T_BS[:3, 2]) with its vertical part removed, y' = z' x x'. Same physical data.
    rest = imu[imu[:, 0] < imu[0, 0] + 1.0, 1:4].mean(0); zp = rest / np.linalg.norm(rest)
    cz = T_BS[:3, 2]; xp = cz - zp * (cz @ zp); xp /= np.linalg.norm(xp); yp = np.cross(zp, xp)
    Rb = np.stack([xp, yp, zp])                                                           # v_body' = Rb v_imu
    imu[:, 1:4] = imu[:, 1:4] @ Rb.T; imu[:, 4:7] = imu[:, 4:7] @ Rb.T
    R4 = np.eye(4); R4[:3, :3] = Rb
    T_BS = R4 @ T_BS
    from viobench.tools.geometry import quaternion_to_matrix, matrix_to_quaternion
    Rw = quaternion_to_matrix(gt[:, 4:8]) @ Rb.T                                            # R_world_body' = R_world_imu Rb^T
    gt[:, 4:8] = matrix_to_quaternion(Rw)
    print('simframe: rest accel', np.round(rest, 2), '-> camera axis in body\'', np.round(T_BS[:3, 2], 2), flush=True)
g0, g1 = gt[0, 0] + 0.1, gt[-1, 0] - 0.1
usable = np.where((cam_t > g0 + 0.1) & (cam_t < g1))[0]
if a.seconds > 0:
    n_per = int(round(a.seconds * 20)); n_eps = len(usable) // n_per
    cuts = [(e * n_per, (e + 1) * n_per) for e in range(n_eps)]
else:
    n_max = int(round(a.max_seconds * 20)); cuts = []
    for s0 in range(0, len(usable), n_max):
        s1 = min(len(usable), s0 + n_max)
        if s1 - s0 >= a.min_seconds * 20: cuts.append((s0, s1))
    n_eps = len(cuts)
print(f'{name}: {len(cam_t)} frames, gt {g0:.1f}-{g1:.1f} s, hfov {hfov:.1f} deg -> {n_eps} episodes ' + str([round((b - a_) / 20, 1) for a_, b in cuts]), flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def load(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


for e in range(n_eps):
    idx = usable[cuts[e][0]:cuts[e][1]]
    ts, te = cam_t[idx[0]], cam_t[idx[-1]]
    im = imu[(imu[:, 0] > ts - 0.06) & (imu[:, 0] <= te + 1e-6)]
    g = gt[(gt[:, 0] >= ts - 0.2) & (gt[:, 0] <= te + 0.2)]
    files = [cam_files[i] for i in idx]
    frames = FrameSequence(lambda k, _f=files: load(_f[k]), len(files), (H, W))
    ep_name = f'{a.prefix}-{name}-{e:02d}'
    config = make_config(width=W, height=H, channels=1, frame_rate_hz=20.0, num_frames=len(idx), hover_seconds=0.0,
                         T_body_camera=T_BS, intrinsics=dict(fx=f, fy=f, cx=W / 2 - 0.5, cy=H / 2 - 0.5), episode_name=ep_name,
                         imu=dict(gyro_noise_std=1.6968e-4 * np.sqrt(200), accel_noise_std=2.0e-3 * np.sqrt(200),
                                  gyro_bias_random_walk=1.9393e-5 / np.sqrt(200), accel_bias_random_walk=3.0e-3 / np.sqrt(200)))
    config['camera']['horizontal_fov_degrees'] = hfov
    ep = Episode(name=ep_name, config=config, frame_times=cam_t[idx], frames=frames, imu=im, ground_truth=g, T_body_camera=T_BS,
                 meta=dict(source='EuRoC MAV dataset (ETH Zurich)', sequence=name, segment=e, undistorted=True, real=True))
    ep = regularize(ep)
    ep.check_consistency()
    p = write_episode(ep, out / f'{ep_name}.zip') if a.zip else write_feed_g8(ep, Path(a.feeds) / ep_name)
    path_len = float(np.sum(np.linalg.norm(np.diff(g[:, 1:4], axis=0), axis=1)))
    print(f'  {p.name}: {ep.num_frames} frames, path {path_len:.1f} m, mean speed {path_len / (te - ts):.2f} m/s, '
          f'filled {ep.meta["regularized"]["filled_frames"]}, resampled {ep.meta["regularized"]["resampled_imu_windows"]}', flush=True)
