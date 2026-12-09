#!/usr/bin/env python3
"""dump.py GROUP m1 m2 ... --sets S1 S2 ...: build one host ensemble of the pool members (S3 flags + pool flags), run it on every
flight with ENS_DUMP, save per member est/<member>/<set>__<flight>.npy (n x 8 float32: x y z, rms speed, dpf centre, depth_avg,
active tracks, resets). Resumable (skips flights whose files exist)."""
import argparse, os, subprocess, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R = Path('/var/tmp/realism-94445/router'); E = R / 'est'; F = Path('/tmp/learned-94445/feeds'); B = Path('/tmp/learned-94445/bin')
VR = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/vins_router')
S3 = '-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2'
POOL = dict(l.rstrip('\n').split('|', 1) for l in open(R / 'pool.txt') if '|' in l)
GROUPS = {'dev': ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'agile-hard-dev', 'agile-xfast-dev', 'normal-dev'],
          'rd': None}


def sets_of(names):
    out = []
    for s in names:
        if s == 'rd': out += sorted(p.name for p in F.iterdir() if p.name.startswith('rd-'))
        elif s in GROUPS: out += GROUPS[s]
        else: out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('group'); ap.add_argument('members', nargs='+'); ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    binp = B / f'host_vr_dump_{a.group}'
    if not binp.exists():
        subprocess.run([str(VR / 'build_ens.sh'), 'host', f'dump_{a.group}'] + [S3 + ' ' + POOL[m] for m in a.members], check=True)
    fl = [d for s in sets_of(a.sets) for d in sorted((F / s).iterdir()) if (d / 'frames.g8').exists()]

    def one(fd):
        outs = [E / m / f'{fd.parent.name}__{fd.name}.npy' for m in a.members]
        if all(o.exists() for o in outs): return
        n = int(open(fd / 'shape.txt').read().split()[0]); K = len(a.members)
        tmp = Path(f'/dev/shm/vrdump_{a.group}_{fd.parent.name}_{fd.name}.f32')
        subprocess.run([str(binp), str(fd)], capture_output=True, env=dict(os.environ, ENS_DUMP=str(tmp)), timeout=1800)
        z = np.fromfile(tmp, np.float32); tmp.unlink(missing_ok=True)
        if not (fd / 'frames.g8').exists() or z.size != n * K * 8: print('FAIL', fd, z.size, n * K * 8); return
        z = z.reshape(n, K, 8)
        for k, o in enumerate(outs):
            o.parent.mkdir(parents=True, exist_ok=True); np.save(str(o) + '.tmp.npy', z[:, k]); Path(str(o) + '.tmp.npy').rename(o)
    with ThreadPoolExecutor(a.workers) as p: list(p.map(one, fl))
    print('done', a.group, len(fl))


if __name__ == '__main__':
    main()
