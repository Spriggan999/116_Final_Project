"""Does the world model capture the effect of the actions? Constant log-multiplier settings are run for real on the
held-out flights (never used to fit the model) and imagined open-loop over whole flights from the same start; the
per-setting mean RMSE changes (vs multipliers 1) are compared.

    python counterfactual.py MODEL.pt [DATA_DIR ...]
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import run  # noqa: E402
import wm   # noqa: E402

CLS = ['rot', 'dir', 'spd', 'pri', 'small', 'q_bg', 'q_acc']


def settings():
    out = {'zero': np.zeros(7)}
    for k, c in enumerate(CLS):
        for v in (-1.0, 1.0):
            a = np.zeros(7); a[k] = v; out[f'{c}{v:+.0f}'] = a
    out['static'] = np.array([-1.9, 1.9, 0, 0, 0, -0.5, -1.0])
    out['anti'] = -out['static']
    return out


def main():
    model = sys.argv[1]
    dirs = sys.argv[2:] or [str(run.ROOT / 'data/it0_zero')]
    va = [e for e in wm.load_buffer(dirs) if wm.is_heldout(e['name'])]
    # one episode per flight (the start state and exogenous inputs are the flight's)
    seen, eps = set(), []
    for e in va:
        if e['name'] not in seen:
            seen.add(e['name']); eps.append(e)
    B = wm.Batcher(eps)
    ens = wm.Ensemble(3); ens.load_state_dict(torch.load(model))
    flights = [run.collect.FEEDS / e['name'].split('__')[0] / e['name'].split('__')[1] for e in eps]
    rows = {}
    wd = run.ROOT / 'cf'; wd.mkdir(exist_ok=True)
    for name, a in settings().items():
        w = np.zeros(21); w[0::3] = 2 * np.arctanh(np.clip(a / 2, -0.999, 0.999))   # soft cap: 2 tanh(b/2) = a
        wf = wd / f'{name}.txt'; run.save_w(wf, w)
        real = run.rmse_eval(run.BIN['lin'], wf, flights)
        imag = wm.imagined_flight_ate(ens, B, const=a)
        rows[name] = (real, imag)
    r0, i0 = rows['zero']
    print(f'{len(flights)} held-out flights; zero: real {r0.mean():.3f} imagined {i0.mean():.3f}')
    dr, di = [], []
    for name, (r, i) in rows.items():
        if name == 'zero':
            continue
        d1, d2 = r - r0, i - i0
        dr.append(d1.mean()); di.append(d2.mean())
        print(f'{name:9s} real {d1.mean():+.3f} (se {d1.std(ddof=1)/math.sqrt(len(d1)):.3f})  imagined {d2.mean():+.3f}  '
              f'per-flight corr {np.corrcoef(d1, d2)[0, 1]:+.2f}')
    print(f'setting-level correlation of mean changes: {np.corrcoef(dr, di)[0, 1]:+.3f}; sign agreement '
          f'{np.mean(np.sign(dr) == np.sign(di)):.2f}')
    out = Path(model).with_suffix('.cf.json')
    out.write_text(json.dumps({k: dict(real=float(r.mean()), imag=float(i.mean())) for k, (r, i) in rows.items()}, indent=1))


if __name__ == '__main__':
    main()
