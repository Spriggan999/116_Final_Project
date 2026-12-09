"""Builds the v8 generators from the v7 ones by explicit, asserted text edits (v7 files stay unchanged):
    scenegen7.py  -> /var/tmp/novel-approaches-94445/private/scenegen8.py   (warehouse8-*)
    forest_ig5.py -> /var/tmp/novel-approaches-94445/private/forest_ig6.py  (forest8-*)
Motivation (real3 v7 report): structure still 0.4-0.6x as close as in the real flights (parallax/m 0.07-0.08 vs 0.13-0.26):
real indoor flights pass 1-3 m from pallets / walls, v7 drones fly down open halls. Run:  python make_v8.py
"""
from pathlib import Path
P = Path('/var/tmp/novel-approaches-94445/private')


def edit(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


s = (P / 'scenegen7.py').read_text()
s = edit(s, '"""v7 (scenegen7.py', '''"""v8 (scenegen8.py, made by real3/tools/make_v8.py from scenegen7.py; v7 unchanged): structure within 1-3 m of the
flight path like the real indoor flights: small buildings (20-34 x 16-26 x 5.5-8 m: real indoor parallax/m 0.15-0.26 means a median depth of 4-7 m), hall 3.2-5.2 m wide and blocked every
5-9 m by pallet-stack islands from alternating sides (a slalom; the hall no longer gives 50 m views), aisles 2.4-3.0 m,
cross aisles every 10-18 m, fly zone capped 1.6-2.8 m above the floor.
v7 (scenegen7.py''')
s = edit(s, "    L, W, H = rng.uniform(36, 75), rng.uniform(26, 44), rng.uniform(8, 12)\n    hw = rng.uniform(3.0, 5.0)",
         "    L, W, H = rng.uniform(20, 34), rng.uniform(16, 26), rng.uniform(5.5, 8)\n    hw = rng.uniform(1.6, 2.6)")
s = edit(s, "            a_w = rng.uniform(3.0, 3.6)", "            a_w = rng.uniform(2.4, 3.0)")
s = edit(s, "        x += rng.uniform(18, 32)", "        x += rng.uniform(10, 18)")
s = edit(s, "        cuts += [x, x + rng.uniform(3.5, 4.5)]", "        cuts += [x, x + rng.uniform(2.5, 3.5)]")
s = edit(s, "FLY_TOP = (2.2, 3.8)    # v7", "FLY_TOP = (1.6, 2.8)    # v8 (v7 2.2-3.8)")
s = edit(s, "    amb = AMB_SCALE * {", '''    # ---- v8: hall blockers: pallet-stack islands from alternating sides every 5-9 m (slalom, short views, surfaces 1-3 m away)
    bx = rng.uniform(3.0, 6.0); bside = int(rng.integers(2)); n_block = 0
    while bx < L - 4.0:
        span = rng.uniform(0.45, 0.65) * (yh1 - yh0)
        y_lo = yh0 if bside == 0 else yh1 - span
        bkind = str(rng.choice(kinds_f)); y = y_lo
        while y + 0.8 <= y_lo + span + 0.05:
            nz = int(rng.integers(1, 3)); z = 0.0
            for iz in range(nz):
                load(bx, y, z, 1.2, 0.8, bkind if iz == nz - 1 else 'boxes', hmax=1.25); z += 1.3
            y += 0.85
        if rng.random() < 0.5:                                             # second pallet row behind (thicker island)
            y = y_lo
            while y + 0.8 <= y_lo + span + 0.05:
                load(bx + 1.25, y, 0.0, 1.2, 0.8, str(rng.choice(kinds_f)), hmax=1.25); y += 0.85
        bside = 1 - bside; n_block += 1; bx += rng.uniform(5.0, 9.0)
    amb = AMB_SCALE * {''')
s = edit(s, "kind='warehouse7'", "kind='warehouse8', blockers=n_block")
s = edit(s, "        path = out / f'warehouse7-{a.seed:03d}-{k:03d}.glb'", "        path = out / f'warehouse8-{a.seed:03d}-{k:03d}.glb'")
(P / 'scenegen8.py').write_text(s)

f = (P / 'forest_ig5.py').read_text()
f = edit(f, '"""v7 (forest_ig5.py', '''"""v8 (forest_ig6.py, made by real3/tools/make_v8.py from forest_ig5.py; v7 unchanged): trunks and understorey within
1-3 m of the path: smaller forests (S 40-50 m, fly margin 7 m: same triangle budget -> denser trees), tree spacing floor 2.4-4.0 m (v7 3.2-5.5),
bushes A/14 and plants A/35 (v7 A/18, A/45), fly zone capped 1.6-2.6 m above the highest ground (v7 1.8-3.2).
v7 (forest_ig5.py''')
f = edit(f, "    S = rng.uniform(44, 60)", "    S = rng.uniform(40, 50)")
f = edit(f, "    fm = FLY_MARGIN\n", "    fm = 7.0   # v8: FLY_MARGIN 10 -> 7 m (smaller forests keep a 26-36 m fly zone)\n")
f = edit(f, "FLY_TOP = (1.8, 3.2)    # v7", "FLY_TOP = (1.6, 2.6)    # v8 (v7 1.8-3.2; 1.2-2.2 left no collision-free route)")
f = edit(f, "    spacing = max(rng.uniform(3.2, 5.5),", "    spacing = max(rng.uniform(2.4, 4.0),")
f = edit(f, "    scatter_lib('bush', A / 18,", "    scatter_lib('bush', A / 14,")
f = edit(f, "    scatter_lib('plant', A / 45,", "    scatter_lib('plant', A / 35,")
f = edit(f, "kind='forest_ig5'", "kind='forest_ig6'")
f = edit(f, "        path = out / f'forest7-{a.seed:03d}-{k:03d}.glb'", "        path = out / f'forest8-{a.seed:03d}-{k:03d}.glb'")
(P / 'forest_ig6.py').write_text(f)
print('wrote scenegen8.py, forest_ig6.py')
