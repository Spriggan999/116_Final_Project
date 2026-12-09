import sys, subprocess; sys.path.insert(0, '/var/tmp/lens-94445'); import lens
from concurrent.futures import ThreadPoolExecutor
def b(n):
    out = f'/tmp/learned-94445/bin/host_lst_{n}'
    import os
    if os.path.exists(out): return
    extra = (lens.EST / n / 'flags.txt').read_text().strip()
    cmd = ['g++', '-O2', '-std=c++17', '-ffp-contract=off', '-I../../../../runtime/native'] + lens.flags_of(extra) + ['solution.cpp', '/var/tmp/rb-94445/host_stress.cpp', '-o', out]
    r = subprocess.run(cmd, cwd=lens.ENS, capture_output=True, text=True)
    if r.returncode: print(n, r.stderr[-500:])
with ThreadPoolExecutor(6) as ex: list(ex.map(b, sys.argv[1:]))
