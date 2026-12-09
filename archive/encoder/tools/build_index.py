"""enc/tools/build_index.py (encdata): scan shards -> enc/data/index/<name>.json (what the loader reads).
usage: build_index.py NAME SHARD_SUBDIR [SHARD_SUBDIR ...] [--splits enc/data/splits.json]
Per clip: location, source/domain/scene/flight, split (from the splits rules), availability, stats (median flow of gap 1,
texture, unified-class pixel shares) and a sampling weight w (rare classes and strong motion get more).
splits.json: {"<source>": {"default": "train", "heldout": false, "scenes": {"<scene>": "val", ...}, "flights": {"<regex>": "val"}}}
"""
import sys, json, glob, re, argparse, zipfile
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S, taxonomy as TX
from concurrent.futures import ThreadPoolExecutor

DATA = Path('/var/tmp/realism-94445/enc/data')
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('subdirs', nargs='+'); ap.add_argument('--splits', default=str(DATA / 'splits.json'))
ap.add_argument('--complete-public', action='store_true', help='exclude public conversions until their completion marker exists')
a = ap.parse_args()
rules = json.loads(Path(a.splits).read_text()) if Path(a.splits).exists() else {}


def split_of(rec):
    r = rules.get(rec['source'], {})
    if r.get('heldout'):
        return 'heldout'
    if rec['scene'] in r.get('scenes', {}):
        return r['scenes'][rec['scene']]
    for pat, sp in r.get('flights', {}).items():
        if re.search(pat, rec.get('flight', '')):
            return sp
    return r.get('default', 'train')


CACHE = DATA / 'index' / '.scan_cache'; CACHE.mkdir(parents=True, exist_ok=True)


def scan(path):
    # per-shard cache (shards are immutable once written): key = path + size + mtime; the split is re-applied on every run
    import hashlib, os
    st_ = os.stat(path); key = hashlib.sha1(f'{path}|{st_.st_size}|{st_.st_mtime_ns}|v2'.encode()).hexdigest()
    cf = CACHE / f'{key}.json'
    if cf.exists():
        out = json.loads(cf.read_text())
    else:
        out = scan_shard(path); tmp = cf.with_suffix('.tmp'); tmp.write_text(json.dumps(out)); tmp.replace(cf)
    sh = S.Shard(path)
    for e in out:
        e['split'] = split_of(sh.clips[e['clip']])
    sh.close()
    return out


def scan_shard(path):
    sh = S.Shard(path); out = []
    rel = str(Path(path).relative_to(DATA))
    for ci, rec in enumerate(sh.clips):
        e = dict(shard=rel, clip=ci, source=rec['source'], domain=rec['domain'], scene=rec['scene'], flight=rec.get('flight', ''), n=rec['n'],
                 size=rec['size'], fov=rec.get('fov'), dt=rec['dt'], avail=rec['avail'], grey=rec.get('grey', 0), split=split_of(rec))
        if rec.get('gaps'):
            e['gaps'] = rec['gaps']
        st = dict(rec.get('stats', {}))
        im = sh.get(ci, 'rgb', 0)
        g = im if im.ndim == 2 else im[..., 1]
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        st['tex'] = float(np.sqrt(gx * gx + gy * gy).mean()); st['mean'] = float(g.mean())
        if im.ndim == 3:   # per-channel RMS contrast and corner strength (Shi-Tomasi min eigenvalue, mean of the top 5 %)
            st['contrast'] = [float(im[..., k].std()) for k in range(3)]
            cs = []
            for k in range(3):
                me = cv2.cornerMinEigenVal(im[..., k].astype(np.float32), 3)
                cs.append(float(np.sort(me.ravel())[-len(me.ravel()) // 20:].mean()))
            st['corner'] = cs
        if rec['avail'].get('sem'):
            lut = TX.make_lut(rec.get('sem_names', {}), rec['source'])
            hist = np.zeros(TX.NUM_CLASSES + 1)
            for f in (0, rec['n'] - 1):
                s = lut[sh.get(ci, 'sem', f)]
                if (s == TX.STAGE).any() and rec['avail'].get('normals'):
                    n, nv = sh.get(ci, 'normals', f)
                    s = TX.resolve_stage(s, n, nv, np.array(rec['gravity'][f], np.float32))
                elif (s == TX.STAGE).any() and rec['avail'].get('depth') and rec['avail'].get('gravity'):
                    n, nv = S.normals_from_depth(sh.get(ci, 'depth', f), rec['K'][f])
                    s = TX.resolve_stage(s, n, nv, np.array(rec['gravity'][f], np.float32))
                s = np.where(s >= TX.NUM_CLASSES, TX.NUM_CLASSES, s)
                hist += np.bincount(s.ravel(), minlength=TX.NUM_CLASSES + 1)
            st['sem'] = [round(float(v), 5) for v in hist / hist.sum()]     # last entry = ignore share
        e['stats'] = st
        out.append(e)
    sh.close()
    return out


paths = sorted(p for d in a.subdirs for p in glob.glob(str(DATA / 'shards' / d / '**' / '*.zip'), recursive=True))
if a.complete_public:
    done = DATA / 'queue' / 'done'
    keep = []
    for path in paths:
        with zipfile.ZipFile(path) as z:
            rec = json.loads(z.read('meta.json'))['clips'][0]
        g = rec.get('gen', {})
        if rec['source'].startswith('ta_') and not (done / ('ta-' + g['env'] + ('' if g.get('diff', 'easy') == 'easy' else '-' + g['diff']))).exists():
            continue
        if rec['source'] == 'midair' and not (done / f"midair-{g['env']}-{g['weather']}-{g['traj']}").exists():
            continue
        keep.append(path)
    paths = keep
with ThreadPoolExecutor(12) as ex:
    entries = [e for part in ex.map(scan, paths) for e in part]
sources = sorted({e['source'] for e in entries})
# ---- class table per domain and sampling weights
table = {'classes': TX.CLASSES + ['ignore'], 'pixel_share': {}, 'clips': {}, 'by_source': {}}
for dom in sorted({e['domain'] for e in entries}):
    ent = [e for e in entries if e['domain'] == dom]
    table['clips'][dom] = {sp: sum(e['split'] == sp for e in ent) for sp in ('train', 'val', 'test', 'heldout')}
    sem = np.array([e['stats']['sem'] for e in ent if 'sem' in e['stats']])
    if len(sem):
        share = sem.mean(0); table['pixel_share'][dom] = [round(float(v), 5) for v in share]
        inv = 1.0 / np.sqrt(np.maximum(share[:-1], 1e-3))
        for e in ent:
            if 'sem' in e['stats']:
                e['w'] = float(np.dot(np.array(e['stats']['sem'][:-1]), inv))
    fm = np.array([e['stats'].get('flow_med', 0.0) for e in ent])
    hi = np.percentile(fm, 80) if len(fm) else 0
    ws = []
    for e, f in zip(ent, fm):
        w = e.get('w', 1.0) * (1.5 if (f > hi and hi > 0) else 1.0)
        ws.append(w)
    m = np.mean(ws) if ws else 1.0
    for e, w in zip(ent, ws):
        e['w'] = round(float(np.clip(w / m, 0.3, 3.0)), 4)
for s in sources:
    ent = [e for e in entries if e['source'] == s]
    table['by_source'][s] = dict(domain=ent[0]['domain'], clips=len(ent), scenes=len({e['scene'] for e in ent}),
                                 splits={sp: sum(e['split'] == sp for e in ent) for sp in ('train', 'val', 'test', 'heldout')})
out = dict(name=a.name, format=S.FORMAT_VERSION, root=str(DATA), sources=sources, class_table=table, entries=entries)
(DATA / 'index').mkdir(exist_ok=True)
p = DATA / 'index' / f'{a.name}.json'; tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(out)); tmp.replace(p)
print(f'{p}: {len(entries)} clips, {len(paths)} shards, sources {sources}')
print(json.dumps(table['by_source'], indent=1))
for dom, sh in table['pixel_share'].items():
    print(dom, {c: round(v, 3) for c, v in zip(table['classes'], sh) if v > 0.002})
