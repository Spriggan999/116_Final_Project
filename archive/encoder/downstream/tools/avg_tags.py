"""avg_tags.py OUT_TAG TAG... : results/OUT_TAG/<set>__<flight>.json = mean 'unaligned' over the replicate tags (flights present in all)."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1] / 'results'; out = R / sys.argv[1]; tags = sys.argv[2:]
names = set.intersection(*[set(p.name for p in (R / t).glob('*.json')) for t in tags])
out.mkdir(exist_ok=True)
for n in sorted(names):
    v = [json.loads((R / t / n).read_text())['unaligned'] for t in tags]
    (out / n).write_text(json.dumps(dict(unaligned=sum(v) / len(v), reps=v)))
print(out.name, len(names), 'flights,', len(tags), 'replicates')
