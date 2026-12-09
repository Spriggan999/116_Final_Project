"""concat.py OUT A B : join two consecutive feed pieces (GT of B re-expressed in A's c0 frame; the 1-frame gap pose is
extrapolated with constant velocity / angular velocity from A's last two GT poses)."""
import sys, numpy as np, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
out, A, B = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
def m2q(R):
    q = []
    for M in R:
        w = np.sqrt(max(1e-12, 1 + M[0, 0] + M[1, 1] + M[2, 2])) / 2
        q.append([(M[2, 1] - M[1, 2]) / (4 * w), (M[0, 2] - M[2, 0]) / (4 * w), (M[1, 0] - M[0, 1]) / (4 * w), w])
    q = np.array(q); return q / np.linalg.norm(q, axis=1, keepdims=True)
na, ga, *_ = diag.load(A); nb, gb, *_ = diag.load(B)
Ra = diag.q2m(ga[:, 3:]); Rb = diag.q2m(gb[:, 3:])
R0 = Ra[-1] @ (Ra[-2].T @ Ra[-1]); p0 = ga[-1, :3] + (ga[-1, :3] - ga[-2, :3])   # pose of B's frame 0 in A's c0
P = p0 + gb[:, :3] @ R0.T; R = np.einsum('ij,njk->nik', R0, Rb)
g = np.concatenate([ga, np.column_stack([P, m2q(R)])]); g.tofile(out / 'gt.f64')
for fn in ['frames.g8', 'imu.f64', 'frame_times.f64']:
    with open(out / fn, 'wb') as o:
        for s in (A, B): o.write((s / fn).read_bytes())
shutil.copy(A / 'config.json', out / 'config.json')
sa = (A / 'shape.txt').read_text().split(); sb = (B / 'shape.txt').read_text().split()
(out / 'shape.txt').write_text(f"{int(sa[0]) + int(sb[0])} {sa[1]} {sa[2]} {sa[3]} {int(sa[4]) + int(sb[4])}\n")
print(out.name, g.shape)
