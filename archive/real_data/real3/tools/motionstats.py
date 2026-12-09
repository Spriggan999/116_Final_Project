"""Motion statistics (realstats.imu_stats + motion_stats) of imugen npz flights:  python motionstats.py NPZ_DIR [NPZ_DIR ...]"""
import sys, json, glob
import numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/real3/tools')
from realstats import imu_stats, motion_stats
K = ['speed_mean', 'gyro_norm_mean', 'vel_axis_angle_med', 'acc_rms_lo', 'acc_rms_mid', 'gyro_rms_lo', 'path']
for d in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f'{d}/*.npz')):
        z = np.load(f, allow_pickle=True); cfg = json.loads(str(z['cfg'])) if 'cfg' in z else None
        m = z['imu16'].astype(np.float64); imu = np.column_stack([float(z['t0']) + 0.005 * np.arange(len(m)), m]); gt = z['gt'].astype(np.float64); ft = z['ft'].astype(np.float64)
        st = imu_stats(imu); st.update(motion_stats(gt, ft, imu, cfg)); rows.append(st)
    if rows: print(f'{d.split("/")[-1]:28s} n={len(rows)} ' + ' '.join(f'{k}={np.median([r[k] for r in rows]):.3g}' for k in K), flush=True)
