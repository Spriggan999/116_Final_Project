"""Publish audited MAIN snapshots from completed atomic shards; no test examples are decoded."""
from pathlib import Path
from collections import defaultdict, Counter
import json,os,subprocess,shutil,time,sys,hashlib
E=Path('/var/tmp/realism-94445/enc');D=E/'data'

def atomic_json(path, obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=1));tmp.replace(path)

def publish():
    subprocess.run([sys.executable,str(E/'tools/make_splits.py')],cwd=E,check=True)
    subprocess.run([sys.executable,str(E/'tools/build_index.py'),'main_partial','main','real','--splits',str(D/'splits_main.json'),'--complete-public'],cwd=E,check=True)
    p=D/'index/main_partial.json';j=json.loads(p.read_text());ent=j['entries']
    errors=[];ids=set();flights=defaultdict(set);scenes=defaultdict(set);hssd_families=defaultdict(set)
    dev_names={x.name for x in Path('/var/tmp/realism-94445/real2/feeds/sets/real2-dev').iterdir()}
    for e in ent:
        key=(e['source'],e['shard'],e['clip'])
        if key in ids:errors.append(f'duplicate clip {key}')
        ids.add(key)
        flights[(e['source'],e['scene'],e['flight'])].add(e['split'])
        if e['source']=='hssd':hssd_families[e['scene'].split('_')[0]].add(e['split'])
        if not e['source'].startswith('ta_'):scenes[(e['source'],e['scene'])].add(e['split'])
        if not (D/e['shard']).exists():errors.append('missing shard '+e['shard'])
        if e['domain']=='real' and e['scene'] not in dev_names:errors.append('real feed outside dev '+e['scene'])
        if e['source']=='procthor_s3' and not 60<=int(e['scene'].rsplit('-',1)[1])<=69:errors.append('unexpected ProcTHOR s3 scene '+e['scene'])
        if e['source']=='procthor' and not 20<=int(e['scene'].rsplit('-',1)[1])<=59:errors.append('unexpected ProcTHOR scene '+e['scene'])
        if e['source'].startswith('ours_'):
            seed=int(e['scene'].rsplit('-',2)[1])
            if e['source'] in ('ours_s3wh','ours_s3fo'):
                if seed not in set(range(1401,1417))|{1451,1452}:errors.append('s3 generator scene outside the reserved training seeds '+e['scene'])
            elif not 900<=seed<1000:errors.append('non-new generated scene '+e['scene'])
    ta_env=defaultdict(set)
    for e in ent:
        if e['source'].startswith('ta_'):ta_env[e['scene']].add((e['source'],'heldout' if e['split']=='heldout' else 'used'))
    for k,v in ta_env.items():
        if len(v)>1:errors.append(f'TartanAir environment in several sources/roles {k}: {v}')
    for k,v in flights.items():
        if len(v)>1:errors.append(f'trajectory leakage {k}: {v}')
    for k,v in scenes.items():
        if len(v)>1:errors.append(f'scene leakage {k}: {v}')
    for k,v in hssd_families.items():
        if len(v)>1:errors.append(f'HSSD prefix-family leakage {k}: {v}')
    counts={}
    for dom in ('room','warehouse','forest','real'):
        de=[e for e in ent if e['domain']==dom]
        counts[dom]={s:sum(e['split']==s for e in de) for s in ('train','val','test','heldout')}
        counts[dom]['train_pairs']=sum(sum(max(0,e['n']-g) for g in (1,2,4) if not e.get('gaps') or g in e['gaps']) for e in de if e['split']=='train')
    ready=not errors and all(counts[d]['train'] and counts[d]['val'] for d in ('room','warehouse','forest'))
    audit=dict(timestamp=time.strftime('%F %T'),ready=ready,clips=len(ent),counts=counts,sources=j['class_table']['by_source'],errors=errors,
        incomplete_public_excluded=True,scope='All shard metadata checked; no test examples decoded. New synthetic scenes use held-back catalogue/seed identities; real sources are DEV only.',
        missing_val_domains=[d for d in ('room','warehouse','forest') if not counts[d]['val']],
        heldout_available=[d for d in ('room','warehouse','forest') if counts[d]['heldout']])
    audit['family_audit_passed'] = not any(len(v)>1 for v in hssd_families.values())
    audit['scene_family_policy'] = 'HSSD catalogue prefix before underscore, conservative grouping'
    data=p.read_bytes();digest=hashlib.sha256(data).hexdigest()
    snapshot=D/'index'/f'main-snapshot-{digest[:16]}.json'
    if not snapshot.exists():
        tmp=snapshot.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(snapshot)
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==digest
    audit.update(index_path=str(snapshot),index_name=snapshot.stem,index_sha256=digest,split_rules_sha256=hashlib.sha256((D/'splits_main.json').read_bytes()).hexdigest())
    atomic_json(D/'index/main_audit.json',audit)
    if errors:raise RuntimeError(errors)
    name='main_partial'
    if ready:
        tmp=D/'index/main.ready.tmp';shutil.copyfile(p,tmp);tmp.replace(D/'index/main.json')
        atomic_json(D/'MAIN_READY.json',audit);name='main'
    else:
        (D/'MAIN_READY.json').unlink(missing_ok=True)
    note='## Snapshot status\n\nThis is a growing dataset snapshot, not a claim that every planned source is finished. '
    note+='Scene-disjoint train/val are available in all three labelled domains.\n' if ready else 'Not ready for generalisation training: missing validation domains '+', '.join(audit['missing_val_domains'])+'.\n'
    note+='Only completed TartanAir environment and MidAir trajectory conversions enter the index. Test examples were not decoded for this audit. '
    note+='Held-out source domains currently available: '+', '.join(audit['heldout_available'])+'.\n'
    (D/'SPLITS_notes.md').write_text(note)
    subprocess.run([sys.executable,str(E/'tools/write_splits_md.py'),name],cwd=E,check=True)
    print('AUDIT',json.dumps(audit),flush=True)
    return ready

if __name__=='__main__':
    while True:
        try:publish()
        except Exception as e:print('PUBLISH ERROR',type(e).__name__,str(e),flush=True)
        if '--watch' not in sys.argv:break
        time.sleep(120)
