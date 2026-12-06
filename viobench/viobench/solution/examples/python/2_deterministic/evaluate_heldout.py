"""Build solution.cpp and evaluate six-second prefixes of 10 public episodes.

Historical filename retained for convenience. Source episodes are
are downloaded through the benchmark's normal conta cache; no simulator needed.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess

import numpy as np
from viobench.episodes import public
from viobench.tools.datasets.episode import FrameSequence
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.metrics import fill_missing_states
from viobench.tools.runner.run import run_episode, summarize
from viobench.tools.runner.sandbox import Limits
from viobench.tools.runner.score import write_estimates


def clip_prefix(episode, seconds=6.0):
    """Keep 120 frames at 20 Hz, preserving initial IMU windows and lazy images.

    Six seconds of samples span 5.95 seconds between frame centers, just as
    60 seconds of public samples span 59.95 seconds. Keep full truth for
    interpolation at the final frame; it is used only by the scorer.
    """
    rate = float(episode.config['episode']['frame_rate_hz'])
    count = int(round(seconds * rate))
    if count < 3 or count > episode.num_frames:
        raise ValueError(f'{episode.key}: cannot extract {seconds:g} seconds')
    frames = FrameSequence(lambda i: episode.frames[i], count,
                           episode.frames.shape[1:], dtype=episode.frames.dtype)
    config = deepcopy(episode.config)
    config['episode']['num_frames'] = count
    meta = deepcopy(episode.meta)
    meta['evaluation_clip'] = dict(start_frame=0, frames=count,
                                   requested_duration_s=seconds)
    imu_end = np.searchsorted(episode.imu[:, 0],
                              episode.frame_times[count - 1] + episode.TIME_TOLERANCE,
                              side='right')
    return replace(episode, config=config, meta=meta,
                   frame_times=episode.frame_times[:count], frames=frames,
                   imu=episode.imu[:imu_end])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', type=Path,
                        default=Path(__file__).parent / 'evaluation_public_6s')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    sdk = root / 'build/toolchain/wasi-sdk/bin/clang++'
    wasm = args.out / 'solution.wasm'
    subprocess.run([str(sdk), '-O2', '-msimd128', '-fno-exceptions',
                    '-I' + str(root / 'runtime/native'),
                    str(Path(__file__).with_name('solution.cpp')),
                    '-mexec-model=reactor', '-Wl,--initial-memory=67108864',
                    '-o', str(wasm)], check=True)
    if len(public) != 10 or len({entry['hash'] for entry in public}) != 10:
        raise RuntimeError('Expected exactly 10 distinct published public episodes')
    (args.out / 'manifest.json').write_text(json.dumps(public, indent=2))
    engine, limits = Engine(), Limits()
    rows, reports, fuels = [], [], []
    for index, ep in enumerate(episodes(public), start=1):
        ep = clip_prefix(ep)
        print(f'[{index}/10] Evaluating {ep.key} ({ep.duration:.2f} s)', flush=True)
        log_dir = args.out / 'logs' / ep.key
        log_dir.mkdir(parents=True, exist_ok=True)
        report, estimates, fuel = run_episode(wasm, ep, engine, limits, log_dir)
        reports.append(report)
        fuels.append(fuel)
        truth = ep.ground_truth_state()
        # Match official scoring for failures: missing states become identity/origin.
        filled = fill_missing_states(estimates)
        row = dict(key=ep.key, hash=ep.hash, duration_s=float(ep.duration),
                   clip=ep.meta['evaluation_clip'],
                   completed=report.completed, failure=report.failure,
                   unaligned_mean_error_m=float(np.linalg.norm(
                       filled[:, :3] - truth[:, :3], axis=1).mean()),
                   unaligned_ate_rmse_m=report.metrics['ate_rmse'],
                   sim3_ate_rmse_m=report.metrics['sim3_ate_rmse'],
                   fuel_per_frame_max=report.fuel_per_frame_max,
                   fuel_per_frame_mean=report.fuel_per_frame_mean,
                   fuel_total=report.fuel_total,
                   fuel_init=report.fuel_init)
        rows.append(row)
        write_estimates(log_dir, ep.frame_times, estimates)
        np.save(log_dir / 'fuel.npy', fuel, allow_pickle=False)
        np.savez(log_dir / 'trajectory.npz', times=ep.frame_times,
                 truth=truth, estimates=estimates)
        (log_dir / 'report.json').write_text(json.dumps(report.as_dict(), indent=2))
        print(json.dumps(row), flush=True)
    if len(rows) != 10:
        raise RuntimeError(f'Expected 10 episodes; evaluated {len(rows)}')
    result = dict(episode_set='public', clip_duration_s=6.0, clip_start_frame=0,
                  solution=str(wasm), limits=asdict(limits),
                  episodes=rows, summary=summarize(reports, fuels),
                  means={key: float(np.mean([r[key] for r in rows])) for key in
                         ('unaligned_mean_error_m', 'unaligned_ate_rmse_m',
                          'sim3_ate_rmse_m')})
    path = args.out / 'results.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result['means'], indent=2))
    summary = result['summary']
    print('Fuel across all episodes (step calls):')
    print(f"  Maximum/frame: {summary['fuel_per_frame_max']:,.0f}")
    print(f"  Mean/frame:    {summary['fuel_per_frame_mean']:,.2f}")
    print(f"  Median/frame:  {summary['fuel_per_frame_median']:,.2f}")
    print(f"  P95/frame:     {summary['fuel_per_frame_p95']:,.2f}")
    print(f"  P99/frame:     {summary['fuel_per_frame_p99']:,.2f}")
    print(f"  Total steps:   {summary['fuel_total']:,.0f}")
    print(f"  Total init:    {sum(r.fuel_init for r in reports):,}")
    print(f"Completed {result['summary']['completed']}/10; results: {path}")


if __name__ == '__main__':
    main()
