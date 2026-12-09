"""enc/tools/plan_main.py (encdata): writes the render chunks of the MAIN set, data/queue/cN.sh (one GPU-lock turn each) and
data/main_plan.json. Every scene is rendered by exactly one gen_dense call. aa 4, 320x240, clips of 5 frames every 80 frames.
  rooms      HSSD Train125 (train), Val43 (first 21 scenes = val, rest = test), ProcTHOR houses 20-59 (filler)
  warehouse  new scenes: scenegen8 seeds 901-912, scenegen7 951-956, scenegen6 971-974 (held-out source)
  forest     new scenes: forest_ig6 seeds 931-942, forest_ig5 961-966, forest_ig4 981-984 (held-out source)
motion: 'yaw' = tier v8m + v8 yaw-decoupled autopilot (3 knob sets), 'nose' = the task's own nose-first autopilot (tier task)
FOV   : nominal 122.5 (110-135), 97.5 (85-110) or 72.5 (60-85) degrees horizontal, +-12.5 per flight."""
import json
from pathlib import Path
import numpy as np
E = Path('/var/tmp/realism-94445/enc'); Q = E / 'data' / 'queue'; SC = E / 'data' / 'scenes'
KN = []
for k in range(3):
    r = np.random.default_rng(990000 + k); u = lambda a, b: round(float(r.uniform(a, b)), 3)
    KN.append(f'V8_YAW_FREE=1 V8_YAW_SEG={u(0.8, 1.6)} V8_YAW_HOLD={u(6, 14)} V8_YAW_JIT={u(0.01, 0.03)} V8_WEAVE_FLO=0.15 V8_WEAVE_FHI=0.6 '
              f'V8_WEAVE_XY={u(0.03, 0.06)} V8_WEAVE_Z={u(0.01, 0.025)} V8_STOP_P={u(0.2, 0.45)} V8_STOP_LO=1.5 V8_STOP_HI=4 V8_PACE_MOD={u(0.2, 0.5)} V8_VAR=0.6')


def combo(i, nose_every=3):
    motion = 'nose' if i % nose_every == nose_every - 1 else 'yaw'
    j = (i * 7) % 20
    return motion, (122.5 if j < 12 else 97.5 if j < 17 else 72.5)


def calls(source, domain, specs, dur, expo, seed0, nose_every=3, per_call=4, prefix=''):
    """specs: [(index, scene spec)] -> gen_dense command lines grouped by (motion, fov)"""
    groups = {}
    for i, sp in specs:
        groups.setdefault(combo(i, nose_every), []).append((i, sp))
    out = []
    split = []
    for key, items in sorted(groups.items()):
        for k in range(0, len(items), per_call):
            split.append((key, items[k:k + per_call]))
    for (motion, fov), items in split:
        seed = seed0 + items[0][0]
        env = KN[items[0][0] % 3] if motion == 'yaw' else ''
        tier = '--tier v8m --yaw v8' if motion == 'yaw' else "--tier task --yaw ''"
        scenes = ' '.join(f'--scene {sp}' for _, sp in items)
        ident = f'{prefix}{source}-{motion}-{int(fov)}-{items[0][0]}'
        out.append((ident, f'env {env} $PY tools/gen_dense.py --out data/shards/main/{source} --source {source} --domain {domain} {scenes} {tier} --aa 4 '
                           f'--dur {dur} --period 80 --fov {fov} --seed {seed} --expo {expo} --purge --extra CONNECTION_DISTANCE=4.0',
                    [sp for _, sp in items], dict(motion=motion, fov=fov, seed=seed, dur=dur)))
    return out


def hssd(lo, hi, kind='train'):
    # one scene per call: about half of the HSSD scenes give no flyable route for this drone (all flights end at frame 0) and a few
    # abort the process while loading (Assimp); usable scenes get 32 s flights (64 clips) in train, 16 s (32 clips) in val / test
    dur = 32 if kind == 'train' else 16
    return calls('hssd', 'room', [(i, f'hssd-{kind}:{i}') for i in range(lo, hi)], dur, '0.45,1.5', 20000 if kind == 'train' else 21000, per_call=1, prefix='b-' + kind[0])


def proc(lo, hi):
    return calls('procthor', 'room', [(i, f'procthor:ProcTHOR-Train-{i}') for i in range(lo, hi)], 8, '0.45,1.5', 22000, per_call=1, prefix='b-')


def ours(source, domain, name, seeds, dur):
    return calls(source, domain, [(s, str(SC / f'{name}-{s}-000.glb')) for s in seeds], dur, '0.7,1.3', 23000, nose_every=4, per_call=1, prefix='b-')


R = range
# Each chunk = one turn on the GPU lock; its gen_dense calls run 4 at a time (an HSSD reset plans routes for ~60 s on ONE CPU core
# while the GPU idles, so parallel calls cut the lock time 4x; 4 x ~2.5 GB GPU memory).
# c1 (already run in the first lock turn, old sequential format): HSSD train 0-23, val 0-5, warehouse8 901-904, forest8 931-934, ProcTHOR 20-23.
chunks = {
    'c2': hssd(24, 125),
    'c3': hssd(6, 43, 'val') + proc(24, 60) + ours('ours_wh7', 'warehouse', 'warehouse7', R(951, 957), 40) + ours('ours_fo7', 'forest', 'forest7', R(961, 967), 28)
          + ours('ours_wh6', 'warehouse', 'warehouse6', R(971, 975), 40) + ours('ours_fo6', 'forest', 'forest6', R(981, 985), 28)
          + ours('ours_wh8', 'warehouse', 'warehouse8', R(905, 913), 40) + ours('ours_fo8', 'forest', 'forest8', R(935, 943), 28),
}
plan = {}
(Q / 'calls').mkdir(parents=True, exist_ok=True); (E / 'logs' / 'calls').mkdir(parents=True, exist_ok=True)
for name, items in chunks.items():
    if (Q / f'{name}.started').exists():
        print(name, 'already started: not rewritten'); continue
    ids = []
    for ident, cmd, scenes, meta in items:
        (Q / 'calls' / f'{ident}.sh').write_text('#!/usr/bin/env bash\ncd /var/tmp/realism-94445/enc; source tools/env.sh; mkdir -p data/queue/done\n'
                                                f'[ -f data/queue/done/{ident} ] && exit 0\n[ -f data/queue/done/{ident}.failed ] && exit 0\n[ -n "$GUARD" ] && ! bash -c "$GUARD" && exit 0\nt0=$(date +%s)\n{cmd} > logs/calls/{ident}.log 2>&1 && touch data/queue/done/{ident} || touch data/queue/done/{ident}.failed\n'
                                                f'echo "== {ident} $(( $(date +%s) - t0 ))s $([ -f data/queue/done/{ident} ] && echo ok || echo FAILED)"\n')
        ids.append(ident); plan[ident] = dict(chunk=name, scenes=scenes, **meta)
    lines = ['#!/usr/bin/env bash', f'# MAIN render chunk {name} (one GPU-lock turn, 4 gen_dense calls at a time); written by tools/plan_main.py',
             'cd /var/tmp/realism-94445/enc', "xargs -P 4 -I{} bash data/queue/calls/{}.sh <<'IDS'"] + ids + ['IDS', f'echo "CHUNK {name} DONE $(date +%T)"']
    (Q / f'{name}.sh').write_text('\n'.join(lines) + '\n')
    print(name, len(items), 'calls,', sum(len(i[2]) for i in items), 'scenes')
old = json.loads((E / 'data' / 'main_plan.json').read_text()) if (E / 'data' / 'main_plan.json').exists() else {}
old.update(plan); (E / 'data' / 'main_plan.json').write_text(json.dumps(old, indent=1))
