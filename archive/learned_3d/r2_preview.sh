#!/bin/bash
# Run preview.py with the simulator renderer environment.  bash preview.sh SCENE.glb OUT.png [args]
PY=/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python
eval "$($PY - <<'PYEOF'
import sys, shlex
from pathlib import Path
sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
sys.executable = '/home/cc/eecs116/fa26/class/eecs116-aaq/.conda/envs/myenv/bin/python'
from generate import environment
env = environment(Path('/var/tmp/novel-approaches-94445'))
for k in ('HYPERLUX_CACHE_DIR', 'CUDA_CACHE_PATH', 'TMPDIR', 'XDG_CACHE_HOME', 'CONTA_CACHE', 'CONTA_SEARCH_PATHS', 'PATH'):
    print(f'export {k}={shlex.quote(env[k])}')
PYEOF
)"
exec $PY /var/tmp/novel-approaches-94445/private/r2_preview.py "$@"
