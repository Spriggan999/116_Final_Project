#!/usr/bin/env python3
"""lens.py: single-member runs (dumped positions) + offline ensemble averaging for learned_ens.
  lens.py run NAME "EXTRA -D flags" SETS...   build host single member (base rb + extra), run, store xyz float64 per flight
  lens.py ens NAME1 NAME2 ... --sets SETS     offline mean of positions -> unaligned RMSE per flight, paired vs first name
Positions stored in /var/tmp/lens-94445/est/NAME/SET__FLIGHT.npy (float32 xyz, NaN after failure)."""
import os, sys, subprocess, json, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ENS = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/learned_ens')
FEEDS = Path('/tmp/learned-94445/feeds'); EST = Path('/var/tmp/lens-94445/est'); BIN = Path('/tmp/learned-94445/bin')
RB = "-DSD_ADAPT=5 -DSELECT_SIMD=1 -DSCORE_LANES=1 -DLK_LAZY=1 -DROW_FAST=1 -DMIRROR_SIMD=1 -DREKEY_CROP=1 -DINIT_DEFER=1 -DRANK_PRE=48 -DIMU_ALIGN=40 -DVP_CAP=5"
LIN = "-DLEARN=1 -DLEARN_LIN=1 -DLEARN_HEADER=\"policy_lin.h\""
GROUPS = {
  'dev': ['s3-dev', 's3-warehouse-dev', 's3-forest-dev'] + sorted(p.name for p in FEEDS.glob('rd-*')) + ['agile-hard-dev', 'agile-xfast-dev', 'normal-dev'],
  'test': ['s3-test', 's3-warehouse-test', 's3-forest-test', 's4-warehouse', 's4-forest'] + sorted(p.name for p in FEEDS.glob('rt-*'))
          + ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast', 'euroc-mh'],
}
CLASS = lambda s: ('s3' if s.startswith('s3') or s.startswith('s4') else 'rd' if s.startswith('rd-') else 'rt' if s.startswith('rt-') else 'euroc' if s.startswith('euroc') else 'stage2')

def flights(sets):
    out = []
    for name in sets:
        for s in GROUPS.get(name, [name]):
            out += [(s, d) for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
    return out

def flags_of(extra):
    base = subprocess.run(['bash', str(ENS / 'tools/flags.sh')], capture_output=True, text=True).stdout
    return base.split() + RB.split() + ['-DLEARN=1', '-DLEARN_LIN=1', '-DLEARN_HEADER="policy_lin.h"'] + extra.split()

def build(name, extra):
    b = BIN / f'host_lle_{name}'
    cmd = ['g++', '-O2', '-std=c++17', '-ffp-contract=off', '-I../../../../runtime/native'] + flags_of(extra) + ['solution.cpp', 'tools/host_run.cpp', '-o', str(b)]
    r = subprocess.run(cmd, cwd=ENS, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr[-3000:])
    (EST / name).mkdir(parents=True, exist_ok=True)
    (EST / name / 'flags.txt').write_text(extra + '\n')
    return b

def run_one(b, name, s, d):
    out = EST / name / f'{s}__{d.name}.npy'
    if out.exists(): return
    tmp = Path(f'/dev/shm/lens_{os.getpid()}_{s}_{d.name}.f64')
    r = subprocess.run([str(b), str(d), str(tmp)], capture_output=True, text=True, timeout=900)
    e = np.fromfile(tmp, dtype=np.float64).reshape(-1, 13); tmp.unlink()
    np.save(out, e[:, :3].astype(np.float64))

def gt(d):
    return np.fromfile(d / 'gt.f64', dtype=np.float64).reshape(-1, 7)[:, :3]

def rmse(p, g):
    p = p.copy(); bad = ~np.isfinite(p).all(1)
    if bad.any(): p[np.argmax(bad):] = 0.0       # failure: rest zero-filled
    return float(np.sqrt(((p - g) ** 2).sum(1).mean()))

def ens_rmse(names, s, d, mode='mean'):
    P = np.stack([np.load(EST / n / f'{s}__{d.name}.npy') for n in names])
    if mode == 'median' and len(names) > 2: p = np.median(P, 0)
    else: p = P.mean(0)
    return rmse(p, gt(d))

def main():
    if sys.argv[1] == 'run':
        name, extra, sets = sys.argv[2], sys.argv[3], sys.argv[4:]
        b = build(name, extra)
        fl = flights(sets)
        with ThreadPoolExecutor(int(os.environ.get('W', 6))) as ex: list(ex.map(lambda x: run_one(b, name, *x), fl))
        print('done', name, len(fl))
    elif sys.argv[1] == 'ens':
        args = sys.argv[2:]; i = args.index('--sets'); members, sets = args[:i], args[i + 1:]
        mode = os.environ.get('MODE', 'mean')
        ref = members[0].split('+'); fl = flights(sets)
        rows = []
        for s, d in fl:
            rows.append((s, d.name, ens_rmse(ref, s, d), [ens_rmse(m.split('+'), s, d, mode) for m in members[1:]]))
        report(rows, members)

def report(rows, members):
    import collections
    print('ref =', members[0])
    for mi, m in enumerate(members[1:]):
        by = collections.defaultdict(list)
        for s, f, r, v in rows:
            by[CLASS(s)].append((r, v[mi])); by['ALL'].append((r, v[mi]))
        line = []
        for c in ['s3', 'rd', 'rt', 'stage2', 'euroc', 'ALL']:
            if c not in by: continue
            a = np.array(by[c]); dd = a[:, 1] - a[:, 0]
            line.append(f'{c} {a[:,0].mean():.3f}->{a[:,1].mean():.3f} ({dd.mean():+.3f}±{dd.std(ddof=1)/np.sqrt(len(dd)):.3f} {int((dd<0).sum())}/{len(dd)} max {a[:,1].max():.1f})')
        print(f'{m:40s} ' + ' | '.join(line))

if __name__ == '__main__':
    main()
