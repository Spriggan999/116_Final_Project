"""vspec.py : spec + fuel for variant candidates. swap_<v> = D+k1 with the base member replaced by variant v (base = most redundant
1.0177 x (6.39M + 1.278M x r_v) for adds, r_v = single-member sandbox max fuel of v / base member (6 episodes)."""
import json, re
from pathlib import Path
D = ['base', 'mf40', 'spx', 'w13', 'z26']; k = lambda m: f'sf_mb_{m}_k'
V = sorted(p.name[len('sf_mv_'):-len('_k')] for p in Path('/tmp/learned-94445/bin').glob('sf_mv_*_k'))
def mx(w):
    t = Path(f'/var/tmp/realism-94445/proxy/logs/sb_{w}.txt').read_text(); m = re.search(r'MEAN ate .* max fuel ([\d,]+)', t)
    return int(m.group(1).replace(',', '')) if m else None
fb = mx('mb_base_k'); S = {'D': [[f'sf_mb_{m}' for m in D], 0], 'Dk': [[k(m) for m in D], 0]}; F = {'D': 6.5e6, 'Dk': 6.5e6}
print('base member max fuel', fb)
for v in V:
    f = mx(f'mv_{v}_k'); r = f / fb if f and fb else float('nan'); mv = f'sf_mv_{v}_k'
    for t in D[1:]:
        S[f's{t}_{v}'] = [[k(m) if m != t else mv for m in D], 0]; F[f's{t}_{v}'] = 1.0177 * (6.39e6 + 1.278e6 * (r - 1))
    S[f'add_{v}'] = [[k(m) for m in D] + [mv], 0]; F[f'add_{v}'] = 1.0177 * (6.39e6 + 1.278e6 * r)
    print(f'{v:6s} member max fuel {f} ratio {r:.3f} -> swap {F[f"sz26_{v}"]/1e6:.2f}M add {F[f"add_{v}"]/1e6:.2f}M')
json.dump(S, open('/dev/shm/proxy/spec_v.json', 'w')); json.dump(F, open('/dev/shm/proxy/fuel_v.json', 'w'))
