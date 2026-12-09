"""One house of a simulate_hard.py level, usage: gen_level.py OUT SEED EPISODES SCENE LEVEL"""
import os, subprocess, sys
from pathlib import Path
D = '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data'
sys.path.insert(0, D)
import simulate_hard as sh
from generate import environment
out, seed, eps, scene, level = sys.argv[1:6]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
tpl = out / 'hyperdrone_world.h.in'; sh.render_template(level, tpl)
root = Path('/var/tmp') / f'novel-approaches-{os.getuid()}'
env = environment(root); env['VIOBENCH_SPOOL'] = str(root / 'scratch' / 'spool_fresh')
code = ('import sys; from pathlib import Path; from viobench.tools.datasets.generate import simulation; '
        f'simulation.TEMPLATE = Path({str(tpl)!r}); from viobench.tools.cli import main; sys.exit(main(sys.argv[1:]))')
subprocess.run([sys.executable, '-c', code, 'simulate', '-o', str(out), '--no-video', '--scene-names', scene,
                '--episodes', eps, '--seed', seed], env=env, check=True)
