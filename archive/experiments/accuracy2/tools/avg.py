"""avg.py NAME PH... : res/NAME_avg/<tag>.json = mean over phases of res/NAME_pPH (flights present in all)"""
import sys, json
from pathlib import Path
R = Path('/var/tmp/realism-94445/accuracy2/res'); name = sys.argv[1]; phs = sys.argv[2:]
ds = [R / f'{name}_p{p}' for p in phs]; od = R / f'{name}_avg'; od.mkdir(exist_ok=True)
for j in ds[0].glob('*.json'):
    if all((d / j.name).exists() for d in ds):
        v = [json.loads((d / j.name).read_text())['unaligned'] for d in ds]
        (od / j.name).write_text(json.dumps(dict(unaligned=sum(v) / len(v))))
