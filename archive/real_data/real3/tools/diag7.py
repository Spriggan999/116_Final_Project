"""Per-flight join: os101 host result (evalreal cache: unaligned, sim3, scale) + realstats motion/scene stats.
    python diag7.py SET... [--bin BIN]   (runs evalreal first if needed)"""
import sys, json, hashlib, subprocess
from pathlib import Path
import numpy as np
PY = '/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python'
B = '/tmp/learned-94445/bin/host_vhix_vfy_os'
a = sys.argv[1:]
if '--bin' in a: i = a.index('--bin'); B = a[i + 1]; del a[i:i + 2]
subprocess.run([PY, '/var/tmp/realism-94445/real2/tools/evalreal.py', B, '--sets', *a, '--workers', '10'], capture_output=True)
h = hashlib.sha1(Path(B).read_bytes()).hexdigest()[:16]
EC = Path('/var/tmp/realism-94445/real2/evalcache') / h; ST = Path('/var/tmp/realism-94445/real3/stats')
K = ['speed_mean', 'gyro_norm_mean', 'acc_rms_lo', 'acc_rms_mid', 'gyro_rms_lo', 'invdepth_med', 'vel_axis_angle_med']
print(f'{"flight":40s} {"unal":>6s} {"sim3":>6s} {"scale":>5s} {"len":>4s} {"path":>5s} {"drift/m":>7s} ' + ' '.join(f'{k[:10]:>10s}' for k in K))
for s in a:
    for f in sorted(EC.glob(f'{s}__*.json')):
        r = json.loads(f.read_text()); n = f.stem.split('__', 1)[1]
        st = ST / f'{s.replace("r3-", "")}__{n}.json'; st = json.loads(st.read_text()) if st.exists() else {}
        print(f'{s[:12]+"/"+n[-26:]:40s} {r["unaligned"]:6.2f} {r["sim3"]:6.2f} {r["scale"]:5.2f} {r["n"]/20:4.0f} {r["path"]:5.0f} {r["drift_per_m"]:7.3f} '
              + ' '.join(f'{st.get(k, np.nan):10.3g}' for k in K))
