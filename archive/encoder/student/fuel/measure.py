"""measure.py BENCH.wasm [--json OUT.json] : fuel of every kernel case in the official sandbox.
per-row fuel = (fuel(2R rows) - fuel(R rows)) / R ; fixed = fuel(R rows) - R * per-row - empty step."""
import sys, json
import numpy as np
import gen_bench
from harness import Bench


def main(wasm):
    b = Bench(wasm); empty = b.run(0, 1); rows = []
    assert b.run(0, 5) == empty
    for c in gen_bench.cases():
        R = (60 if c['step'] == 2 else 30) if c['op'] == 'read' else 4
        f1, f2 = b.run(c['id'], R), b.run(c['id'], 2 * R)
        assert b.run(c['id'], R) == f1, 'fuel not deterministic'
        per = (f2 - f1) / R; fixed = f1 - R * per - empty
        rows.append(dict(name=c['name'], op=c['op'], prec=str(c.get('prec', c.get('tb', ''))), macs_row=c['macs_row'], outs_row=c['outs_row'], fuel_row=per,
                         fuel_per_mac=per / c['macs_row'] if c['macs_row'] else None, fuel_per_out=per / c['outs_row'], fixed=fixed))
    print(f"empty step (bench skeleton): {empty} fuel")
    print(f"{'case':34s} {'MAC/row':>9s} {'fuel/row':>10s} {'fuel/MAC':>9s} {'fuel/out':>9s} {'fixed':>6s}")
    for r in rows:
        print(f"{r['name']:34s} {r['macs_row']:9d} {r['fuel_row']:10.1f} {(r['fuel_per_mac'] if r['fuel_per_mac'] else float('nan')):9.3f} {r['fuel_per_out']:9.2f} {r['fixed']:6.0f}")
    if '--json' in sys.argv: json.dump(dict(empty=empty, rows=rows), open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
    return rows


if __name__ == '__main__':
    main(sys.argv[1])
