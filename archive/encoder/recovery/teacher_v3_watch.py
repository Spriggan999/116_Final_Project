"""teacher-s-v3 snapshot watcher helper. Owner: encteacher.
    $PY recovery/teacher_v3_watch.py check   -> exit 0 and print the new train source names (comma list) once a ready snapshot adds
                                                a non-public TRAIN source absent from snapshot bb4e6580 (05:33); exit 1 otherwise
    $PY recovery/teacher_v3_watch.py pin     -> pin it to recovery/main-teacher-v3.json (read-only), audit splits, leak check
                                                against the dev feeds + all val/held-out scenes; writes recovery/main-teacher-v3-audit.json;
                                                exit 0 = OK, 2 = leak/audit failure (do not train)
"""
import hashlib, json, os, re, sys
from pathlib import Path
E = Path('/var/tmp/realism-94445/enc')
BASE = E / 'data/index/main-snapshot-bb4e65805b638954.json'   # snapshot current when v3 was prepared (05:33; has ours_fo7/wh7 train)
OUT = Path(os.environ.get('V3_OUT', E / 'recovery/main-teacher-v3.json'))
AUD = Path(os.environ.get('V3_AUD', E / 'recovery/main-teacher-v3-audit.json'))
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
DEV = ['yaw-dev', 'r3-v7f-dev', 'r3-v8f-dev', 'real2-dev', 's3-dev', 's3-forest-dev', 's3-warehouse-dev']


def train_sources(entries):
    return {e['source'] for e in entries if e['split'] == 'train'}


def ready():
    mr = json.load(open(E / 'data/MAIN_READY.json'))
    if not mr.get('ready') or mr.get('errors') or not mr.get('family_audit_passed', True):
        return None
    p = Path(mr['index_path'])
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != mr['index_sha256']:
        return None
    new = json.loads(raw)
    added = sorted(train_sources(new['entries']) - train_sources(json.load(open(BASE))['entries']))
    added = [s for s in added if not s.startswith(('real', 'ta_', 'midair', 'hssd')) and s != 'procthor']
    # including both ours_s3wh and ours_s3fo, or anything new after 08:45
    n_new = sum(1 for e in new['entries'] if e['split'] == 'train' and e['source'] in added)
    import time
    late = time.localtime().tm_hour * 60 + time.localtime().tm_min >= 8 * 60 + 45
    if not added or (not late and (n_new < 1500 or not {'ours_s3wh', 'ours_s3fo'} <= set(added))):
        return None
    return p, raw, new, added


def scene_keys(name):
    """'sim-forest-101-000-0003' / 'forest-101-000' -> ('forest-101-000', {101}) ; numbers >= 100 are generator seeds"""
    s = re.sub(r'^sim-', '', name)
    s = re.sub(r'-\d{4}$', '', s)
    return s.lower(), {int(x) for x in re.findall(r'\d+', s) if int(x) >= 100}


def main():
    r = ready()
    if sys.argv[1] == 'check':
        if not r:
            sys.exit(1)
        print(','.join(r[3])); return
    p, raw, new, added = r
    sha = hashlib.sha256(raw).hexdigest()
    code = open(E / 'recovery/teacher_main_snapshot.py').read().split('\nif OUT.exists()')[0]
    ns = {}; exec(code, ns)
    counts = ns['audit'](new)                    # trajectory / scene / HSSD-family split conflicts -> AssertionError
    trn = [e for e in new['entries'] if e['split'] == 'train' and e['source'] in added]
    tr_scenes = {e['scene'] for e in trn}
    ev_scenes = {(e['source'], e['scene']) for e in new['entries'] if e['split'] in ('val', 'test', 'heldout')}
    dev = {}
    for s in DEV:
        for d in sorted((FEEDS / s).iterdir()) if (FEEDS / s).exists() else []:
            dev[d.name] = scene_keys(d.name)
    probs = []
    for sc in sorted(tr_scenes):
        k, seeds = scene_keys(sc)
        for fname, (dk, dseeds) in dev.items():
            if k == dk or (seeds & dseeds and k.split('-')[0].rstrip('0123456789') == dk.split('-')[0].rstrip('0123456789')):
                probs.append(f'train scene {sc} vs dev feed {fname}')
        for src, es in ev_scenes:
            ek, eseeds = scene_keys(es)
            if k == ek or (seeds and seeds & eseeds and k.split('-')[0].rstrip('0123456789') == ek.split('-')[0].rstrip('0123456789')):
                probs.append(f'train scene {sc} vs eval scene {src}/{es}')
    rep = {'index_path': str(p), 'index_sha256': sha, 'new_train_sources': added, 'new_train_clips': len(trn),
           'new_train_scenes': sorted(tr_scenes), 'split_counts': counts, 'dev_feeds_checked': len(dev),
           'leak_problems': probs, 'ok': not probs}
    if not probs:
        if not OUT.exists():
            OUT.write_bytes(raw); os.chmod(OUT, 0o444)
        assert hashlib.sha256(OUT.read_bytes()).hexdigest() == sha, 'pinned v3 snapshot differs from the new snapshot'
    json.dump(rep, open(AUD, 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'new_train_scenes'}, indent=1))
    sys.exit(0 if not probs else 2)


if __name__ == '__main__':
    main()
