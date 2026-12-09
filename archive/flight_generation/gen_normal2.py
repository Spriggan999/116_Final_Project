"""Normal-difficulty (default settings, start hover) dev flights, one house per call. usage: gen_normal2.py OUT SEED EPISODES SCENE"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
from generate import environment
out, seed, eps, scene = sys.argv[1:5]
root = Path('/var/tmp') / f'novel-approaches-{os.getuid()}'
env = environment(root)
env['VIOBENCH_SPOOL'] = '/tmp/learned-94445/spool3'
subprocess.run([sys.executable, '-m', 'viobench', 'simulate', '-o', out, '--no-video', '--scene-names', scene,
                '--episodes', eps, '--seed', seed], env=env, check=True)
