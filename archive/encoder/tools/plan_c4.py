"""enc/tools/plan_c4.py (encdata, 2026-12-05): chunk c4 = agile flights on TRAINING scenes of our generators.
tier 's3xfast' (= gen_stage3_glb 'xfast') with the nose-first autopilot (measured on 24 s test flights: speed RMS 1.13 m/s warehouse /
0.98 forest, yaw rate RMS 0.37-0.43 rad/s; the first 'host' tier with v8 yaw knobs gave only 0.59 m/s, 0.10 rad/s and was used for
h-ours_fo7-961/962/964/965 only), FOV 75-135 per flight (--fov 105 --fovr 30), 8 flights x 32 s,
aa 4. Ids h-<source>-<seed>; '# needs: <glb>' lets render_resume.py wait for scenes still being generated (make_scenes2.sh).
Val/test scenes (ours_wh8 903/904, ours_fo8 933/934, ours_wh7 953, ours_fo7 963) and held-out sources are NOT used."""
import numpy as np
from pathlib import Path
E = Path('/var/tmp/realism-94445/enc'); Q = E / 'data' / 'queue'; SC = E / 'data' / 'scenes'
SKIP = {903, 904, 933, 934, 953, 963}
# 04:44 disk: only the 18 NEW scenes (+ the 4 fo7 calls already rendered), 4 flights x 32 s per call (~60-80 MB)
specs = ([('ours_wh8', 'warehouse', 'warehouse8', s) for s in range(913, 919)]
         + [('ours_fo8', 'forest', 'forest8', s) for s in range(943, 949)]
         + [('ours_wh7', 'warehouse', 'warehouse7', s) for s in range(957, 960)]
         + [('ours_fo7', 'forest', 'forest7', s) for s in [961, 962, 964, 965] + list(range(967, 970))])
ids = []
for src, dom, name, seed in specs:
    if seed in SKIP:
        continue
    r = np.random.default_rng(250000 + seed); u = lambda a, b: round(float(r.uniform(a, b)), 3)
    kn_unused = (f'V8_YAW_FREE=1 V8_YAW_SEG={u(0.8, 1.6)} V8_YAW_HOLD={u(4, 10)} V8_YAW_JIT={u(0.01, 0.03)} V8_WEAVE_FLO=0.15 V8_WEAVE_FHI=0.6 '
          f'V8_WEAVE_XY={u(0.03, 0.06)} V8_WEAVE_Z={u(0.01, 0.025)} V8_STOP_P=0 V8_PACE_MOD={u(0.1, 0.3)} V8_VAR=0.6')
    i = f'h-{src}-{seed}'
    glb = SC / f'{name}-{seed}-000.glb'; ids.append(i)
    if (Q / 'done' / i).exists():
        continue
    (Q / 'calls' / f'{i}.sh').write_text(f"""#!/usr/bin/env bash
# needs: {glb}
cd /var/tmp/realism-94445/enc; source tools/env.sh; mkdir -p data/queue/done
[ -f data/queue/done/{i} ] && exit 0
[ -f data/queue/done/{i}.failed ] && exit 0
[ -f {glb} ] || exit 0
[ -n "$GUARD" ] && ! bash -c "$GUARD" && exit 0
t0=$(date +%s)
$PY tools/gen_dense.py --out data/shards/main/{src} --source {src} --domain {dom} --scene {glb} --tier s3xfast --yaw '' --aa 4 --flights 4 --dur 32 --period 80 --fov 105 --fovr 30 --seed {26000 + seed} --expo 0.5,1.5 --tag agile --extra CONNECTION_DISTANCE=4.0 > logs/calls/{i}.log 2>&1 && touch data/queue/done/{i} || touch data/queue/done/{i}.failed
echo "== {i} $(( $(date +%s) - t0 ))s $([ -f data/queue/done/{i} ] && echo ok || echo FAILED)"
""")
(Q / 'c4.sh').write_text("# chunk c4 (tools/plan_c4.py): agile flights\ncat <<'IDS'\n" + '\n'.join(ids) + '\nIDS\n')
print(len(ids), 'calls')
