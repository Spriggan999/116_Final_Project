"""Builds the v7 generators from the v6 ones by explicit, asserted text edits (v6 files stay unchanged):
    scenegen6.py  -> /var/tmp/novel-approaches-94445/private/scenegen7.py   (warehouse7-*)
    forest_ig4.py -> /var/tmp/novel-approaches-94445/private/forest_ig5.py  (forest7-*)
Every edit is motivated by a measured sim-vs-real gap (real3/tools/realstats.py; notes in SCENE_REALISM.md "v7").
Run:  python make_v7.py
"""
from pathlib import Path

P = Path('/var/tmp/novel-approaches-94445/private')


def edit(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


# ------------------------------------------------------------------ warehouses
s = (P / 'scenegen6.py').read_text()
s = edit(s, '"""Procedural BIG warehouses, version 4', '''"""v7 (scenegen7.py, made by real3/tools/make_v7.py from scenegen6.py; v6 unchanged). Gaps measured against real indoor
flights (EuRoC machine hall / Vicon room, M3ED arena; realstats.py) and what v7 changes:
  - structure too far away (derotated parallax per metre 0.05-0.08 vs real 0.15-0.25 rad/m): smaller halls 36-75 x 26-44
    x 8-12 m, narrower open hall, and a fly zone (region annotation) capped at FLY_TOP m above the floor -> the drone flies
    at 0.5-4 m between racks and props like hand-flown real flights instead of at 5-8 m in a 100 m hall.
  - lighting too flat / too bright (v6 renders: mean 150, low dynamic range; real: dark halls with bright lamps, windows):
    ambient x AMB_SCALE, lamp power x LAMP_SCALE, more open doors / windows (high-contrast daylight patches); the v7
    sensor layer (sensor7.py) then sets the exposure (auto-exposure) like a real camera.
Procedural BIG warehouses, version 4''')
s = edit(s, "    L, W, H = rng.uniform(60, 120), rng.uniform(32, 52), rng.uniform(12, 16)\n    hw = rng.uniform(6.0, 9.0)",
         "    L, W, H = rng.uniform(36, 75), rng.uniform(26, 44), rng.uniform(8, 12)\n    hw = rng.uniform(3.0, 5.0)")
s = edit(s, "    amb = {'lamps': rng.uniform(0.11, 0.17), 'daylight': rng.uniform(0.14, 0.2), 'mixed': rng.uniform(0.12, 0.18)}[scheme]",
         "    amb = AMB_SCALE * {'lamps': rng.uniform(0.11, 0.17), 'daylight': rng.uniform(0.14, 0.2), 'mixed': rng.uniform(0.12, 0.18)}[scheme]\n"
         "    B.regions = [dict(label='warehouse', floor=0.3, height=float(rng.uniform(*FLY_TOP)) - 0.3, polygon=[(1.5, 1.5), (L - 1.5, 1.5), (L - 1.5, W - 1.5), (1.5, W - 1.5)])]")
s = edit(s, "    E = rng.uniform(30, 55) * (zl / 8.0) ** 2 * min(len(lamps), 60)", "    E = LAMP_SCALE * rng.uniform(30, 55) * (zl / 8.0) ** 2 * min(len(lamps), 60)")
s = edit(s, "    p_open = {'lamps': 0.0, 'daylight': 0.6, 'mixed': 0.35}[scheme]", "    p_open = {'lamps': 0.15, 'daylight': 0.7, 'mixed': 0.5}[scheme]")
s = edit(s, "A6 = Path('/var/tmp/realism-94445/assets_4d/glb6')",
         "A6 = Path('/var/tmp/realism-94445/assets_4d/glb6')\nAMB_SCALE = 0.35       # v7: lower ambient -> darker shadows, higher dynamic range\n"
         "LAMP_SCALE = 1.0\nFLY_TOP = (2.2, 3.8)    # v7: fly-zone ceiling above the floor (m)")
s = edit(s, "kind='warehouse6'", "kind='warehouse7'")
s = edit(s, "        path = out / f'warehouse6-{a.seed:03d}-{k:03d}.glb'", "        path = out / f'warehouse7-{a.seed:03d}-{k:03d}.glb'")
(P / 'scenegen7.py').write_text(s)

# ------------------------------------------------------------------ forests
f = (P / 'forest_ig4.py').read_text()
f = edit(f, '"""Forests v6 = forest_ig3.py', '''"""v7 (forest_ig5.py, made by real3/tools/make_v7.py from forest_ig4.py; v6 unchanged). Gaps measured against the real
M3ED forest flights (realstats.py) and what v7 changes:
  - structure too far away (parallax per metre 0.03 vs real 0.13 rad/m; v6 drones fly up to 16 m over the terrain and look
    over the canopy at the backdrop): fly zone capped at FLY_TOP m above the highest ground, flatter terrain (relief
    0.5-1.6 m) so the cap is low everywhere, smaller forests (S 44-60 m: same triangle budget -> denser trees).
  - understorey: bushes A/18 (v6 A/70), plants A/45 (A/110), grass clumps x2.6 and taller, more dead wood -> the real\n    flights' dense low vegetation.
Forests v6 = forest_ig3.py''')
f = edit(f, "    S = rng.uniform(70, 95)", "    S = rng.uniform(44, 60)")
f = edit(f, "    hgt = (sg.fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.8, 3.0)",
         "    hgt = (sg.fractal(rng, size=n, octaves=4, base=2) - 0.5) * rng.uniform(0.5, 1.6)")
f = edit(f, "    B.regions = [dict(label='forest', floor=float(hgt.min()) - 1.0, height=float(np.ptp(hgt)) + 16.0,",
         "    B.regions = [dict(label='forest', floor=float(hgt.min()) - 1.0, height=float(np.ptp(hgt)) + 1.0 + float(rng.uniform(*FLY_TOP)),")
f = edit(f, "    scatter_lib('bush', A / 70, 0.6, 1.3, 2, height=1.4)\n    scatter_lib('plant', A / 110, 0.5, 0.9, 1, sink=0.02, height=0.5)",
         "    scatter_lib('bush', A / 18, 0.6, 1.4, 1.2, height=1.4, pref=None)\n    scatter_lib('plant', A / 45, 0.5, 0.9, 0.8, sink=0.02, height=0.5, pref=None)")
f = edit(f, "    nt = int(A * 3.2); c = rng.uniform(0.5, S - 0.5, (nt, 2)); kk = 6", "    nt = int(A * 7.0); c = rng.uniform(0.5, S - 0.5, (nt, 2)); kk = 7")
f = edit(f, "hh = rng.uniform(0.12, 0.5, nt * kk)", "hh = rng.uniform(0.15, 0.65, nt * kk)")
f = edit(f, "    scatter(['dead_tree_trunk', 'dead_tree_trunk_02'], A / 260,", "    scatter(['dead_tree_trunk', 'dead_tree_trunk_02'], A / 150,")
f = edit(f, "    scatter(['dry_branches_medium_01', 'pine_roots'], A / 180,", "    scatter(['dry_branches_medium_01', 'pine_roots'], A / 90,")
f = edit(f, "LIB = '/var/tmp/realism-94445/ig/glb2_lt'", "LIB = '/var/tmp/realism-94445/ig/glb2_lt'\nFLY_TOP = (1.8, 3.2)    # v7: fly-zone ceiling above the highest ground (m)")
f = edit(f, "kind='forest_ig4'", "kind='forest_ig5'")
f = edit(f, "        path = out / f'forest6-{a.seed:03d}-{k:03d}.glb'", "        path = out / f'forest7-{a.seed:03d}-{k:03d}.glb'")
(P / 'forest_ig5.py').write_text(f)
print('wrote scenegen7.py, forest_ig5.py')
