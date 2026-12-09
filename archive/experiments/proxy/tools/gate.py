"""gate.py IN.json OUT.json : gated candidates: sims rows keep each candidate, real rows of every non-D candidate := D+k1 (Dk)."""
import sys, json
J = json.load(open(sys.argv[1]))
for k, v in J['real'].items():
    for c in v:
        if c not in ('D', 'Dk'): v[c] = v['Dk']
json.dump(J, open(sys.argv[2], 'w'))
