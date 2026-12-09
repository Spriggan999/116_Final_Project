"""Green-only host-replay feed written straight from an Episode (no episode zip, no RGB frames.u8):
same files as `viobench feed --resolution 320x240` + make_feeds.py (frames.g8 = green channel)."""
import json, os, shutil
from pathlib import Path
import numpy as np
from viobench.tools import abi


def write_feed_g8(episode, final, resolution=(320, 240)):
    final = Path(final); tmp = final.parent.parent / '.work' / final.name   # outside feeds/all: pipe_euroc2.sh's empty glob 'rm -rf feeds/all/*.tmp' must not hit it
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    config, frames = episode.adapt(resolution)
    h, w = config['height'], config['width']
    (tmp / 'config.json').write_text(json.dumps(config))
    with open(tmp / 'frames.g8', 'wb') as f:
        for fr in frames:
            fr = np.asarray(fr, dtype=np.uint8)
            assert fr.shape[:2] == (h, w)
            f.write(np.ascontiguousarray(fr[..., 1] if fr.ndim == 3 else fr).tobytes())
    np.asarray(episode.frame_times, dtype='<f8').tofile(tmp / 'frame_times.f64')
    imu = np.ascontiguousarray(episode.delivered_imu(), dtype='<f8'); imu.tofile(tmp / 'imu.f64')
    np.ascontiguousarray(episode.ground_truth_relative(), dtype='<f8').tofile(tmp / 'gt.f64')
    (tmp / 'shape.txt').write_text(f'{episode.num_frames} {h} {w} {abi.CHANNELS} {len(imu)}\n')
    shutil.rmtree(final, ignore_errors=True); os.replace(tmp, final)
    return final
