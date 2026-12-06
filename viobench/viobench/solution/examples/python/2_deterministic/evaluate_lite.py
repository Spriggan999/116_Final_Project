"""Build solution_lite.cpp and evaluate all 10 full public HyperDrone episodes."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def write_report(path, result):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)


def evaluate_public(wasm, public, out):
    import numpy as np
    from viobench.tools.runner.run import EpisodeReport, evaluate, summarize
    from viobench.tools.runner.sandbox import Limits

    signature = hashlib.sha256(wasm.read_bytes()).hexdigest()
    limits = Limits()
    reports, fuels = [], []
    for index, source in enumerate(public, 1):
        digest = source['hash']
        episode_out = out / 'episodes' / digest
        checkpoint = episode_out / 'report.json'
        fuel_path = episode_out / 'logs' / digest / 'fuel.npy'
        saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        reusable = (saved is not None and saved.get('solution_sha256') == signature
                    and saved.get('limits') == asdict(limits)
                    and len(saved.get('episodes', [])) == 1
                    and saved['episodes'][0]['hash'] == digest and fuel_path.exists())
        if reusable:
            print(f'[{index}/10] Reusing saved result: {digest}', flush=True)
            result = saved
        else:
            print(f'[{index}/10] Evaluating full episode: {digest}', flush=True)
            result = evaluate(wasm, [source], output_dir=episode_out, limits=limits,
                              log=lambda message: print(message, flush=True))
            result['solution_sha256'] = signature
            write_report(checkpoint, result)
        reports.append(EpisodeReport(**result['episodes'][0]))
        fuels.append(np.load(fuel_path, allow_pickle=False))
        combined = {key: value for key, value in result.items()
                    if key not in ('episodes', 'summary', 'elapsed_s')}
        combined.update(episode_set='public', expected_episodes=10,
                        summary=summarize(reports, fuels),
                        episodes=[report.as_dict() for report in reports])
        write_report(out / 'report.json', combined)
    return combined


def print_means(result):
    reports = result['episodes']
    if len(reports) != 10 or len({r['hash'] for r in reports}) != 10:
        raise RuntimeError('Expected results for 10 distinct public episodes')
    metrics = reports[0]['metrics']
    means = {key: mean(r['metrics'][key] for r in reports) for key in metrics}
    means['fuel_per_frame_mean'] = mean(r['fuel_per_frame_mean'] for r in reports)
    means['fuel_per_frame_max'] = mean(r['fuel_per_frame_max'] for r in reports)
    result['means'] = means

    print('\nMean results across all 10 full public episodes (equal weight per episode):', flush=True)
    print(f"  Completed:                   {result['summary']['completed']}/10")
    print(f"  Sim(3) ATE RMSE:             {means['sim3_ate_rmse']:.6f} m")
    print(f"  Unaligned ATE RMSE:          {means['ate_rmse']:.6f} m")
    print(f"  Translation RPE RMSE:       {means['rpe_translation_rmse']:.6f} m / 1 s")
    print(f"  Rotation RPE RMSE:          {math.degrees(means['rpe_rotation_rmse']):.6f} deg / 1 s")
    print(f"  Rotation RMSE:              {math.degrees(means['rotation_rmse']):.6f} deg")
    print(f"  Velocity RMSE:              {means['velocity_rmse']:.6f} m/s")
    print(f"  Angular velocity RMSE:      {means['angular_velocity_rmse']:.6f} rad/s")
    print(f"  Final drift:                {means['final_drift']:.6f} m")
    print(f"  Mean fuel/frame:            {means['fuel_per_frame_mean']:,.2f}")
    print(f"  Mean of episode peak fuel:  {means['fuel_per_frame_max']:,.2f}")
    print(f"  Maximum fuel across set:    {result['summary']['fuel_per_frame_max']:,}")
    if result['summary']['completed'] != 10:
        print('  Failed episodes are included using the official fallback scoring.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'report-lite-public',
                        help='Output directory for report.json, trajectories, and videos')
    parser.add_argument('--cache-dir', type=Path,
                        default=Path(os.environ.get('CONTA_CACHE') or
                                     Path(tempfile.gettempdir()) / f'viobench-{os.getuid()}' / 'conta'),
                        help='Episode download cache (default: CONTA_CACHE, otherwise local /tmp)')
    args = parser.parse_args()

    from viobench.episodes import public
    from viobench.tools.cli import run_with_large_stack
    from conta import config_from_environment

    previous_cache = config_from_environment().cache
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ['CONTA_CACHE'] = str(args.cache_dir.resolve())
    # Reuse existing downloads without copying them into the new cache.
    search_paths = os.environ.get('CONTA_SEARCH_PATHS', '').split(os.pathsep)
    if previous_cache and previous_cache != os.environ['CONTA_CACHE']:
        search_paths.append(previous_cache)
    os.environ['CONTA_SEARCH_PATHS'] = os.pathsep.join(p for p in search_paths if p)
    print(f"Episode cache: {os.environ['CONTA_CACHE']}", flush=True)

    if len(public) != 10 or len({entry['hash'] for entry in public}) != 10:
        raise RuntimeError('Expected exactly 10 distinct published public episodes')
    workspace = HERE.parents[2]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    wasm = out / 'solution_lite.wasm'
    print('Building solution_lite.cpp...', flush=True)
    subprocess.run([
        str(workspace / 'build/toolchain/wasi-sdk/bin/clang++'),
        '-O2', '-msimd128', '-fno-exceptions', '-DVIO_LITE=1',
        '-I' + str(workspace / 'runtime/native'), str(HERE / 'solution_lite.cpp'),
        '-mexec-model=reactor', '-Wl,--initial-memory=67108864', '-o', str(wasm),
    ], check=True)
    print('Evaluating all 10 full public episodes and saving trajectory videos...', flush=True)
    result = run_with_large_stack(lambda: evaluate_public(wasm, public, out))
    print_means(result)
    report = out / 'report.json'
    write_report(report, result)
    print(f'\nResults saved to {report}', flush=True)
    return 0 if result['summary']['completed'] == 10 else 1


if __name__ == '__main__':
    raise SystemExit(main())
