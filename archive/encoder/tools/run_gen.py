"""Runs a scene generator (unmodified) with the fixed numpy from enc/pydeps on sys.path only (NOT on PYTHONPATH: the generators
start Blender's Python 3.11 for the AO bake, which must not see the cp314 numpy).  python run_gen.py GEN.py OUT --count 1 --seed N"""
import os, runpy, sys
os.environ.pop('PYTHONPATH', None)
gen = os.path.abspath(sys.argv[1]); d = os.path.dirname(gen)
sys.path[:0] = ['/var/tmp/realism-94445/enc/pydeps', d]
import numpy
assert numpy.__version__.startswith('2.3'), numpy.__version__
sys.argv = sys.argv[1:]; os.chdir(d)
runpy.run_path(gen, run_name='__main__')
