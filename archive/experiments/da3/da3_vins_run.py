"""Run vins_fast_s3 (official sandbox) on episodes and save per-frame estimates (N,13) + frame times.
    python da3_vins_run.py WASM OUTDIR EP.zip ... [--workers 4]   (skips episodes already done)"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def run_one(job):
    binary, source, out = job
    from viobench.tools.datasets.sources import episodes
    from viobench.tools.runner.engine import Engine
    from viobench.tools.runner.run import run_episode
    from viobench.tools.runner.sandbox import Limits
    ep = next(iter(episodes([source])))
    log = Path(out) / 'log' / Path(source).stem
    log.mkdir(parents=True, exist_ok=True)
    report, est, fuel = run_episode(Path(binary), ep, Engine(), Limits(), log)
    np.savez(Path(out) / (Path(source).stem + '.npz'), est=est, t=ep.frame_times, fuel=fuel)
    (Path(out) / (Path(source).stem + '.json')).write_text(json.dumps(report.as_dict(), indent=1, default=float))
    return Path(source).stem, report.metrics['ate_rmse'], report.metrics['sim3_ate_rmse']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('wasm'); ap.add_argument('out'); ap.add_argument('episodes', nargs='+')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    jobs = [(a.wasm, e, a.out) for e in a.episodes if not (Path(a.out) / (Path(e).stem + '.npz')).exists()]
    with ProcessPoolExecutor(a.workers) as pool:
        for k, ate, s3 in pool.map(run_one, jobs):
            print(f'{k:36s} ate {ate:.3f}  sim3 {s3:.3f}', flush=True)
