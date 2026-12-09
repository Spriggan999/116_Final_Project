"""avgm.py OUT DIR... : res/OUT/<tag>.json = mean over res/DIR (flights present in all)"""
import sys, json
from pathlib import Path
R = Path('/var/tmp/realism-94445/realforest/res'); out = R / sys.argv[1]; ds = [R / d for d in sys.argv[2:]]; out.mkdir(exist_ok=True)
for j in ds[0].glob('*.json'):
    if all((d / j.name).exists() for d in ds):
        v = [json.loads((d / j.name).read_text())['unaligned'] for d in ds]
        (out / j.name).write_text(json.dumps(dict(unaligned=sum(v) / len(v))))
