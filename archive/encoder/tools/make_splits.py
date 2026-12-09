"""enc/tools/make_splits.py (encdata): writes data/splits_main.json (rules for build_index.py) for the MAIN set.
Splits are by scene / environment / trajectory, never by frame:
  hssd      Train125 -> train; Val43: first 21 scenes -> val, last 22 -> test
  procthor  houses 20-59 -> train (filler)
  ours_wh8  scenes 904 -> val, 903 -> test, rest train;  ours_wh7: 953 -> val, rest train;  ours_wh6 -> HELD-OUT source
  ours_fo8  scenes 934 -> val, 933 -> test, rest train;  ours_fo7: 963 -> val, rest train;  ours_fo6 -> HELD-OUT source
  midair    Kite foggy -> val, PLE winter -> test, other conditions train
  ta_wh     AbandonedFactory2 -> test; in every other environment the last trajectory -> val, the rest train
  ta_fo     SeasonalForestSpring -> test; same rule
  ta_rm     TartanAir rooms for TRAINING (Hospital, Restaurant): last trajectory of each env -> val, rest train
  ta_room   HELD-OUT source (all environments)
  ta_wh_ho  HELD-OUT source (TartanAir IndustrialHangar);  ta_fo_ho: HELD-OUT source (TartanAir GreatMarsh)
  real_*    as in the smoke set (unlabelled; one sequence each -> val)"""
import json, glob, sys
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S
D = Path('/var/tmp/realism-94445/enc/data')
cat = json.loads((D / 'room_catalog.json').read_text())
R = {'_comment': 'MAIN set split rules (tools/make_splits.py); see data/SPLITS.md'}
# Conservatively keep scene variants with a shared catalogue prefix in one split.
# Some prefixes occur in both Train125/Val43 or on both sides of our Val43 val/test boundary.
family_split = {n.split('_')[0]: 'test' for n in cat['hssd-val'][21:]}
family_split.update({n.split('_')[0]: 'val' for n in cat['hssd-val'][:21]})
R['hssd'] = dict(default='train', scenes={n: family_split[n.split('_')[0]]
    for n in cat['hssd-train'] + cat['hssd-val'] if n.split('_')[0] in family_split})
R['procthor'] = dict(default='train')
R['ours_wh8'] = dict(default='train', scenes={'warehouse8-904-000': 'val', 'warehouse8-903-000': 'test'})
R['ours_wh7'] = dict(default='train', scenes={'warehouse7-953-000': 'val'})
R['ours_wh6'] = dict(default='train', heldout=True)
R['ours_fo8'] = dict(default='train', scenes={'forest8-934-000': 'val', 'forest8-933-000': 'test'})
R['ours_fo7'] = dict(default='train', scenes={'forest7-963-000': 'val'})
R['ours_fo6'] = dict(default='train', heldout=True)
R['ours_s3wh'] = dict(default='train', scenes={'warehouse-1451-000': 'val', 'warehouse-1452-000': 'val'})
R['ours_s3fo'] = dict(default='train', scenes={'forest-1451-000': 'val', 'forest-1452-000': 'val'})
R['procthor_s3'] = dict(default='train', scenes={'ProcTHOR-Train-68': 'val', 'ProcTHOR-Train-69': 'val'})
R['midair'] = dict(default='train', scenes={'midair-Kite_training-foggy': 'val', 'midair-PLE_training-winter': 'test'})
TEST_ENV = {'ta_wh': 'ta-AbandonedFactory2', 'ta_fo': 'ta-SeasonalForestSpring'}
for src in ('ta_wh', 'ta_fo', 'ta_rm'):
    flights = {}
    for p in glob.glob(str(D / 'shards' / 'main' / src / '*.zip')):
        sh = S.Shard(p)
        g = sh.clips[0].get('gen', {}); env = g.get('env', ''); diff = g.get('diff', 'easy')
        if not (D / 'queue' / 'done' / ('ta-' + env + ('' if diff == 'easy' else '-' + diff))).exists():
            sh.close()
            continue
        for c in sh.clips:   # val = last trajectory per (environment, difficulty); flight = ta-<env>-<diff>-P<nnn>
            flights.setdefault((c['scene'], c['flight'].rsplit('-', 1)[0]), set()).add(c['flight'])
        sh.close()
    R[src] = dict(default='train', scenes={TEST_ENV[src]: 'test'} if src in TEST_ENV else {},
                  flights={f'^{max(fl)}$': 'val' for (sc, _), fl in sorted(flights.items()) if sc != TEST_ENV.get(src) and len(fl) > 1})
R['ta_room'] = dict(default='train', heldout=True)
# Whole TartanAir environments never used for training/val/test (added 2026-12-05): held-out public sources
R['ta_wh_ho'] = dict(default='train', heldout=True)   # IndustrialHangar
R['ta_fo_ho'] = dict(default='train', heldout=True)   # GreatMarsh
R['real_euroc'] = dict(default='train', scenes={'euroc-V1_03_difficult-00': 'val'})
R['real_m3ed'] = dict(default='train', scenes={'m3ed-forest_into_forest_1-01': 'val'})
(D / 'splits_main.json').write_text(json.dumps(R, indent=1))
print('wrote', D / 'splits_main.json', {k: (v.get('flights') or '') for k, v in R.items() if k.startswith('ta_')})
