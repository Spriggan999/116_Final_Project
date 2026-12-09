"""chain.py OUT_DIR PART_DIR... : long feed from consecutive feeds (frames via chain.txt; GT composed, constant-velocity bridge)."""
import sys, os, json, numpy as np
def q2m(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def m2q(R):
    w = np.sqrt(max(1e-12, 1 + R[0,0] + R[1,1] + R[2,2])) / 2
    return np.array([(R[2,1]-R[1,2])/(4*w), (R[0,2]-R[2,0])/(4*w), (R[1,0]-R[0,1])/(4*w), w])
def T(row):
    M = np.eye(4); M[:3, :3] = q2m(row[3:7]); M[:3, 3] = row[:3]; return M
def row(M): return np.concatenate([M[:3, 3], m2q(M[:3, :3])])
out, parts = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
fts, imus, gts = [], [], []
Tc = np.eye(4)
for i, p in enumerate(parts):
    ft = np.fromfile(p + '/frame_times.f64'); imu = np.fromfile(p + '/imu.f64').reshape(-1, 7); gt = np.fromfile(p + '/gt.f64').reshape(-1, 7)
    if i > 0:
        assert abs(ft[0] - fts[-1][-1] - 0.05) < 1e-3, (ft[0], fts[-1][-1])
        A, B = T(gts[-1][-2]), T(gts[-1][-1]); Tc = B @ (np.linalg.inv(A) @ B)
        gt = np.array([row(Tc @ T(r)) for r in gt])
    fts.append(ft); imus.append(imu); gts.append(gt)
ft = np.concatenate(fts); imu = np.concatenate(imus); gt = np.concatenate(gts)
ft.tofile(out + '/frame_times.f64'); imu.tofile(out + '/imu.f64'); gt.tofile(out + '/gt.f64')
open(out + '/config.json', 'w').write(open(parts[0] + '/config.json').read())
s = open(parts[0] + '/shape.txt').read().split()
open(out + '/shape.txt', 'w').write(f'{len(ft)} {s[1]} {s[2]} {s[3]} {len(imu)}')
open(out + '/chain.txt', 'w').write('\n'.join(os.path.abspath(p) for p in parts) + '\n')
if not os.path.exists(out + '/frames.g8'): os.symlink(os.path.abspath(parts[0]) + '/frames.g8', out + '/frames.g8')
print(out, len(ft))
