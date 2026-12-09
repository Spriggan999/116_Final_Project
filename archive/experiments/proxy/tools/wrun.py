"""wrun.py WASM ZIP OUTDIR : official sandbox run, saves estimate.npy + fuel.npy, prints unaligned ATE and max fuel"""
import sys, numpy as np
from pathlib import Path
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.run import run_episode
from viobench.tools.runner.sandbox import Limits
w, z, o = sys.argv[1:4]; Path(o).mkdir(parents=True, exist_ok=True)
ep = next(iter(episodes([z])))
rep, est, fuel = run_episode(Path(w), ep, Engine(), Limits(), Path(o))
np.save(Path(o) / 'estimate.npy', np.asarray(est)); np.save(Path(o) / 'fuel.npy', fuel)
print('ate', rep.metrics['ate_rmse'], 'maxfuel', rep.fuel_per_frame_max, 'completed', rep.completed)
