import sys, json, numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/oracle2/an'); from imuside import q2m, expm, FE
s, f = sys.argv[1], sys.argv[2]; d = FE / s / f; n = int((d / 'shape.txt').read_text().split()[0])
gt = np.fromfile(d / 'gt.f64').reshape(n, 7); ft = np.fromfile(d / 'frame_times.f64')
Rci = np.array(json.loads((d / 'config.json').read_text())['T_cam_imu'])[:3, :3]
Rw = np.einsum('ji,njk,kl->nil', Rci, q2m(gt[:, 3:]), Rci); p = gt[:, :3] @ Rci
js = json.loads(open(f'/tmp/or2-94445/imu/{s}__{f}.json').read()); g = np.array(js['g'])
ci = np.fromfile(f'/tmp/or2-94445/imu/{s}__{f}.imu').reshape(-1, 7)
k0 = 40; R = Rw[k0].copy(); P = p[k0].copy(); V = (p[k0+1] - p[k0-1]) / (ft[k0+1] - ft[k0-1]); t = ft[k0]
i = np.searchsorted(ci[:, 0], t + 1e-6); errs = []
for k in range(k0 + 1, min(n, k0 + 401)):
    while i < len(ci) and ci[i, 0] <= ft[k] + 1e-6:
        dt = ci[i, 0] - t; t = ci[i, 0]; a = R @ ci[i, 1:4] + g
        P = P + V * dt + 0.5 * a * dt * dt; V = V + a * dt; R = R @ expm(ci[i, 4:7] * dt); i += 1
    if (k - k0) % 100 == 0: errs.append((k - k0, np.linalg.norm(P - p[k]), np.degrees(np.linalg.norm(np.array([0]))) ))
print(errs)
