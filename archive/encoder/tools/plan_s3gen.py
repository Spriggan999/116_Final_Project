"""enc/tools/plan_s3gen.py (encdata, 2026-12-05 05:50): chunk c5 = dense-label TRAINING clips from the s3 generators
  ours_s3wh / ours_s3fo: scenegen.py v1 scenes (data/scenes_s3gen, tools/make_scenes_s3gen.sh), seeds 1401-1408 train
                         (8 flights x 32 s, period 48 -> ~104 clips/scene), 1451-1452 val (4 flights, period 80 -> 32 clips/scene)
  procthor_s3:           ProcTHOR houses 60-67 train, 68-69 val (eval rooms are 140-163, 188-191; MAIN procthor uses 20-59)
Motion: gen_stage3_glb tiers (s3xfast even seed / s3hard odd seed), nose-first autopilot, no hover; FOV U(75,135)
(--fov 105 --fovr 30); exposure gain 0.4-1.5 (dark frames). Motion blur U(0-50 ms) = loader augmentation (mblur_p)."""
from pathlib import Path
E = Path('/var/tmp/realism-94445/enc'); Q = E / 'data' / 'queue'; SC = E / 'data' / 'scenes_s3gen'
specs = []
for s in [1451, 1452] + list(range(1401, 1417)):
    for src, dom in (('ours_s3wh', 'warehouse'), ('ours_s3fo', 'forest')):
        specs.append((src, dom, s, f'{SC}/{dom}-{s}-000.glb'))
for h in [68, 69] + list(range(60, 68)):
    specs.append(('procthor_s3', 'room', h, f'procthor:ProcTHOR-Train-{h}'))
ids = []
for src, dom, s, scene in specs:
    val = s in (1451, 1452, 68, 69)
    fl, per = (4, 80) if val else (8, 48)
    if src == 'procthor_s3': fl, per = (4, 80) if val else (6, 48)
    tier = 's3xfast' if s % 2 == 0 else 's3hard'
    i = f'g-{src}-{s}'; ids.append(i)
    needs = f'# needs: {scene}\n' if scene.endswith('.glb') else ''
    guard = f'[ -f {scene} ] || exit 0\n' if scene.endswith('.glb') else ''
    purge = ' --purge' if src == 'procthor_s3' else ''
    (Q / 'calls' / f'{i}.sh').write_text(f"""#!/usr/bin/env bash
{needs}cd /var/tmp/realism-94445/enc; source tools/env.sh; mkdir -p data/queue/done
[ -f data/queue/done/{i} ] && exit 0
[ -f data/queue/done/{i}.failed ] && exit 0
{guard}[ -n "$GUARD" ] && ! bash -c "$GUARD" && exit 0
t0=$(date +%s)
$PY tools/gen_dense.py --out data/shards/main/{src} --source {src} --domain {dom} --scene {scene} --tier {tier} --yaw '' --aa 4 --flights {fl} --dur 32 --period {per} --fov 105 --fovr 30 --seed {27000 + s} --expo 0.4,1.5 --tag s3{'v' if val else 't'}{purge} --extra CONNECTION_DISTANCE=4.0 > logs/calls/{i}.log 2>&1 && touch data/queue/done/{i} || touch data/queue/done/{i}.failed
echo "== {i} $(( $(date +%s) - t0 ))s $([ -f data/queue/done/{i} ] && echo ok || echo FAILED)"
""")
(Q / 'c5.sh').write_text("# chunk c5 (tools/plan_s3gen.py): s3 generator training/val clips\ncat <<'IDS'\n" + '\n'.join(ids) + '\nIDS\n')
print(len(ids), 'calls')
