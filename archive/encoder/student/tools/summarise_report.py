"""summarise_report.py REPORT.json [...]: per-domain table of an eval.py report (val + held-out, rgb and grey input) with baselines."""
import json, sys

K = [('flow_epe_valid', 'flow'), ('flow_epe_zero', 'zero'), ('depth_absrel_metric', 'dAbsRel'), ('depth_absrel_metric_aligned', 'dAligned'),
     ('depth_d1_metric', 'd1'), ('validity_acc', 'valid'), ('sem_miou', 'mIoU'), ('normal_mean_deg', 'nrm')]
for p in sys.argv[1:]:
    d = json.load(open(p))
    print(f"== {p}  step {d.get('step')}  complete {d.get('complete')}")
    bd = d.get('baseline_depth', {})
    print(f"   constant metric depth baseline AbsRel {bd.get('absrel_metric', float('nan')):.3f}")
    for sp in ('val', 'heldout'):
        r = d.get(sp, {})
        fb = d.get('baseline_flow', {}).get(sp, {})
        for col in ('rgb', 'grey'):
            for dom in ('all', 'room', 'warehouse', 'forest'):
                v = r.get(col, {}).get(dom) if isinstance(r.get(col), dict) else None
                if v is None:
                    v = {k.split('/', 2)[2]: x for k, x in r.items() if k.startswith(f'{col}/{dom}/')} if isinstance(r, dict) else {}
                if not v:
                    continue
                f = fb.get(dom, {}).get('farneback_epe', float('nan'))
                print(f"   {sp:7s} {col:4s} {dom:9s} " + ' '.join(f"{n}={v.get(k, float('nan')):.3f}" for k, n in K) + f" farneback={f:.3f}")
