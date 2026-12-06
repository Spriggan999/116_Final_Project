"""Episode zips -> compact feeds the trainer reads directly: 120x160 green (2x2 average of the 320x240 adapted frame,
rounded like data.load_flight), plus imu.f64, gt.f64, frame_times.f64, config.json, shape.txt.

    python tools/compact_feed.py OUT_DIR episode.zip [...]      (uses `viobench feed`, then deletes its RGB frames)
"""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

VIOBENCH = str(Path(sys.executable).parent / 'viobench')


def one(args):
    out, zip_path = args
    final = out / Path(zip_path).stem
    if (final / 'frames.g8').exists():
        return final
    tmp = out / (Path(zip_path).stem + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([VIOBENCH, 'feed', str(zip_path), '-o', str(tmp)], check=True, capture_output=True)
    n, h, w, c, imu_rows = (int(v) for v in (tmp / 'shape.txt').read_text().split())
    rgb = np.memmap(tmp / 'frames.u8', dtype=np.uint8, mode='r', shape=(n, h, w, c))
    g = rgb[..., 1].reshape(n, h // 2, 2, w // 2, 2).astype(np.uint16).sum((2, 4))
    ((g + 2) >> 2).astype(np.uint8).tofile(tmp / 'frames.g8')
    del rgb
    os.remove(tmp / 'frames.u8')
    (tmp / 'shape.txt').write_text(f'{n} {h // 2} {w // 2} 1 {imu_rows}\n')
    tmp.rename(final)
    return final


if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for d in pool.map(one, [(out, z) for z in sys.argv[2:]]):
            print(d)
