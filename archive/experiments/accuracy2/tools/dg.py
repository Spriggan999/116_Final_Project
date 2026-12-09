"""dg.py RESDIR [SET...] : per-flight decomposition (diag.analyse) of stored est files; phase from dir name _pN."""
import sys, re
from pathlib import Path
import numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import analyse
d = Path(sys.argv[1]); sets = sys.argv[2:]; ph = int(re.search(r'_p(\d+)$', d.name).group(1))
F = Path('/tmp/learned-94445/feeds')
print(f'{"flight":44s} {"unal":>6s} {"s_fit":>5s} {"sOnly":>6s} {"yOnly":>6s} {"yawD":>5s} {"s+y":>6s} {"hdMax":>5s} {"rotE":>5s} {"lspd":>5s} err@10/25/50/75/100%  path')
for ef in sorted(d.glob('*.f64')):
    s, f = ef.stem.split('__', 1)
    if sets and s not in sets: continue
    try: r = analyse(F / s / f, ef, ph)
    except Exception as e: print(ef.stem, 'ERR', e); continue
    print(f'{(s+"/"+f)[:44]:44s} {r["unal"]:6.3f} {r["scale_fit"]:5.2f} {r["scale_only"]:6.3f} {r["yaw_only"]:6.3f} {r["yaw_fit_deg"]:5.1f} {r["scale_yaw"]:6.3f} {r["head_err_max"]:5.1f} {r["rot_err_end"]:5.1f} {r["speed_ratio"]:5.2f} ' + ' '.join(f'{e:5.2f}' for e in r['err_q']) + f' {r["path"]:5.0f}')
