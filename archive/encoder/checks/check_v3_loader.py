"""CPU check: data.boost_sources / boost_frac mixes the boosted source into training batches. Owner: encteacher.
    $PY checks/check_v3_loader.py [source] [index]"""
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib  # noqa: F401
from lib.config import load_config
from lib.adapter import make_real_loader

if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else 'ours_wh8'
    ov = ['data.batch_size=16', 'data.workers=2', f'data.boost_sources=[{src}]', 'data.boost_frac=0.25']
    if len(sys.argv) > 2:
        ov.append(f'data.index={sys.argv[2]}')
    cfg = load_config('configs/teacher-s-v2.yaml', ov)
    dl = make_real_loader(cfg, 'train', True, seed=3)
    tot = collections.Counter()
    for i, b in enumerate(dl):
        c = collections.Counter(b['source']); tot.update(c)
        assert len(b['source']) == 16 and b['img0'].shape[0] == 16, len(b['source'])
        if i >= 3:
            break
    print('per 4 batches:', dict(tot))
    assert tot[src] >= 4 * 4, f'boosted source {src} under-represented'
    print('PASS')
