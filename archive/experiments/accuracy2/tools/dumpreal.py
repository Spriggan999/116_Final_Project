"""dumpreal.py SUITE... : host_rf_a2dump on ev.py suite jobs -> res/rdump/<group>__<set>__<rec>__s<k>.mem"""
import sys, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); import ev
B = '/tmp/learned-94445/bin/host_rf_a2dump'; D = Path('/var/tmp/realism-94445/accuracy2/res/rdump'); D.mkdir(parents=True, exist_ok=True)
jobs = [j for s in sys.argv[1:] for j in ev.suite(s)]
def run(j):
    g, rec, feed, k = j; m = D / f'{g}__{feed.parent.name}__{rec}__s{k}.mem'
    if m.exists(): return
    env = dict(os.environ); env['VR_SKIP'] = str(k); env['ENS_DUMP'] = str(m) + '.tmp'
    subprocess.run([B, str(feed), '/dev/null'], env=env, capture_output=True)
    os.rename(str(m) + '.tmp', m)
jobs.sort(key=lambda j: -int((j[2] / 'shape.txt').read_text().split()[0]) + j[3])
with ThreadPoolExecutor(int(os.environ.get('W', '6'))) as p: list(p.map(run, jobs))
print('done', len(jobs))
