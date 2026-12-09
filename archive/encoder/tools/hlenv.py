"""Prints `export` lines for the renderer environment gen_dense.py uses (renderer build cache, scene assets, CUDA cache outside ~).
   eval "$($PY tools/hlenv.py)" """
import os, sys, shlex
from pathlib import Path
sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
from generate import environment
env = environment(Path('/var/tmp') / f'novel-approaches-{os.getuid()}')
for k in ('TMPDIR', 'CONTA_CACHE', 'XDG_CACHE_HOME', 'HYPERLUX_CACHE_DIR', 'CUDA_CACHE_PATH', 'CONTA_SEARCH_PATHS', 'PATH'):
    print(f'export {k}={shlex.quote(env[k])}')
