import os, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
F = Path('/tmp/learned-94445/feeds'); B = ['/tmp/learned-94445/bin/host_rf_rf_os4', '/tmp/learned-94445/bin/dr_drf']
jobs = [f for s in ['r3-v7f-dev', 'r3-v8f-dev', 's3-warehouse-dev2', 's3-forest-dev2', 'train-med'] for f in sorted((F / s).iterdir()) if (f / 'frames.g8').exists()]
def run(f): return [subprocess.run([b, str(f)], capture_output=True, text=True).stdout.split()[1] for b in B]
with ThreadPoolExecutor(3) as p: R = list(p.map(run, jobs))
diff = [(str(j.parent.name + '/' + j.name), r) for j, r in zip(jobs, R) if r[0] != r[1]]
print(len(jobs), 'flights; differing:', len(diff)); [print(' ', d) for d in diff]
