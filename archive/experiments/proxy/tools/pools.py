"""Result pools (per-draw dirs of <set>__<flight>.json) for the models, old dev sets + s5 (proxy/res)."""
import json, numpy as np
from pathlib import Path
V = Path('/var/tmp/realism-94445'); PH = (0, 3, 7, 13)
def dr(base, names): return [V / base / f'{n}_p{p}' for n in names for p in PH]
OLD = {
 'v4':   dr('accuracy2/res', ['a2base', 'c_null1', 'c_null2']),      # dup_mov == v4 on non-r3 sets (g2route)
 'v4r3': dr('g2route/res', ['v4']),                                    # v4 itself (4 draws), used for r3 sets
 'D':    dr('startfix/res', ['v3sm15', 'v3sm15_n1', 'v3sm15_n2']),
 'DmMP': dr('g2route/res', ['DmMP', 'DmMP_n1', 'DmMP_n2']),            # = Dg on zero-translation sims
 'Dt3':  dr('oracle2/res', ['or_or_Dt3', 'or_or_Dt3_n1', 'or_or_Dt3_n2']),
 'k1':   dr('oracle2/res', ['or_or_k1', 'or_or_k1_n1', 'or_or_k1_n2']),
 't3k1': dr('oracle2/res', ['or_or_t3k1', 'or_or_t3k1_n1', 'or_or_t3k1_n2']),
}
def load(dirs):
    out = {}
    for d in dirs:
        for j in Path(d).glob('*.json'):
            v = json.loads(j.read_text()).get('unaligned', np.nan)
            out.setdefault(j.stem, []).append(v)
    return out
def kind(key):
    f = key.split('__', 1)[1]
    return 'room' if ('ProcTHOR' in f or f.split('-')[1][:1].isdigit()) else ('warehouse' if 'warehouse' in f else 'forest')
