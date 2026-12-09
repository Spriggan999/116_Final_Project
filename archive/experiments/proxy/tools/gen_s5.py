"""proxy s5 (copy of learnprior/gen_render_yaw.py): CONTA_CACHE/TMPDIR/XDG in /dev/shm/proxy/scratch. (scenes may be .glb paths): agile no-hover episodes (stage-2 trajectory settings), FoV U(75,135), motion blur U(0,50ms).
usage: gen_agile.py NAME TIER GYRO_BIAS_SCALE SEED EPISODES_PER_SCENE SCENE...
"""
import json, os, subprocess, sys
from pathlib import Path
REPO_DATA = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
sys.path.insert(0, str(REPO_DATA))
from generate import environment
from viobench.tools.datasets.generate import simulation
TIERS = {'hard': ("2.0 3.5 4.0 12.0 2.5 1.2 3.0", 200), 'xfast': ("2.5 4.0 6.0 20.0 3.0 2.0 5.0 0.5", 300),
         'med': ("1.0 2.0 2.0 6.0 1.6 0.6 1.5", 120), 'xxfast': ("3.5 6.0 8.0 25.0 3.5 3.0 8.0 0.5", 400), 'x3fast': ("5.0 8.0 10.0 35.0 4.0 4.0 12.0 0.5", 500)}
# Levels of 5_novel_approaches/data/simulate_hard.py (cruise min/max, accel, jerk, yaw rate) + (IMU white-noise scale,
LEVELS = {'default': ((0.45, 0.8, 0.7, 2.0, 0.8), (1.0, 1.0, 0.0)), 'fast': ((0.8, 1.5, 1.5, 4.0, 1.2), (1.0, 1.0, 0.0)),
          'noisy': ((0.45, 0.8, 0.7, 2.0, 0.8), (2.0, 2.0, 1.0)), 'hard': ((1.0, 2.0, 2.0, 5.0, 1.5), (2.0, 2.0, 1.0)),
          'faster': ((1.5, 3.0, 3.0, 8.0, 1.5), (1.0, 1.0, 0.0)), 'windy': ((0.45, 0.8, 0.7, 2.0, 0.8), (1.0, 1.0, 3.0)),
          'extreme': ((1.5, 3.0, 3.0, 8.0, 1.5), (3.0, 3.0, 2.0))}
for _k, (_ap, _n) in LEVELS.items():
    TIERS['L' + _k] = (' '.join(str(v) for v in _ap), 200)
NAMES = ["CRUISE_SPEED_MIN", "CRUISE_SPEED_MAX", "MAX_ACCELERATION", "MAX_JERK", "MAX_YAW_RATE", "PHASE_ACCELERATION",
         "PHASE_JERK", "TRACKING_MARGIN"]
name, tier, gb, seed, eps, scenes = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
root = Path('/var/tmp') / f'novel-approaches-{os.getuid()}'
out_root = Path(os.environ.get('GEN_OUT_ROOT', str(root / 'episodes')))
out = out_root / name
out.mkdir(parents=True, exist_ok=True)
vals, wp = TIERS[tier]
imu_s, acc_bias_s, wind = LEVELS[tier[1:]][1] if tier.startswith('L') else (1.0, 1.0, 0.0)   # agile tiers: gyro bias from argv
vals = [float(v) for v in vals.split()]
text = simulation.TEMPLATE.read_text()
anchor = "static constexpr TI INITIALIZATION_HOLD_STEPS = @HOLD_STEPS@;"
old_spec = "    struct SPEC: hyperdrone::presets::X500FPVIMU<T, TI> {"
assert anchor in text and text.count(old_spec) == 1
DYN = f"""
    struct DYN: hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI> {{
        using BASE = hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI>;
        using PT = typename BASE::PARAMETERS_TYPE;
        static constexpr typename PT::IMU imu = {{
                {{{{ {{0, (T)(0.28 * {imu_s})}}, {{(T)(0.2 * {acc_bias_s}), (T)0, (T)0.001}} }}}},
                {{{{ {{0, (T)(0.07 * {imu_s})}}, {{(T)(0.02 * {gb}), (T)0, (T)0.0006}} }}}}
        }};
        static constexpr typename PT::Disturbances disturbances = {{{{0, (T){wind}}}, {{0, 0}}}};
        static constexpr PT PARAMETER_VALUES = {{{{{{BASE::dynamics, BASE::integration, BASE::mdp}}, imu}}, disturbances}};
    }};
    struct SPEC: hyperdrone::Specification<T, TI, DYN> {{
        static constexpr TI MAX_ENTITY_SLOTS_PER_INSTANCE = 8;"""
text = text.replace(old_spec, DYN)
text = text.replace(anchor, anchor + "".join(f"\n        static constexpr T {n} = {v!r};" for n, v in zip(NAMES, vals)))
extra = [kv.split('=') for kv in os.environ.get('GEN_EXTRA', '').split(';') if kv.strip()]   # e.g. CONNECTION_DISTANCE=8.0;ROADMAP_NODES=200
text = text.replace(anchor, anchor + "".join(f"\n        static constexpr {'TI' if v.strip().isdigit() else 'T'} {n.strip()} = {v.strip()};" for n, v in extra))
yawm = os.environ.get('IG_YAW', '')   # learnprior: decoupled-yaw autopilot
if yawm:
    seg, spin = (float(v) for v in yawm.split(','))
    inc = "#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/operations_cpu.h>"
    assert text.count(inc) == 1
    text = text.replace(inc, f"#define VIOL_YAW_SEG {seg!r}\n#define VIOL_YAW_SPIN {spin!r}\n#include \"/var/tmp/realism-94445/learnprior/autopilot/tracking_yaw.h\"\n" + inc)
tpl = out / 'hyperdrone_world.h.in'
tpl.write_text(text)
(out / 'generation.json').write_text(json.dumps(dict(tier=tier, autopilot=vals, gyro_bias_scale=gb, imu_noise=imu_s, accel_bias_scale=acc_bias_s, wind=wind,
                                                     hover=0, waypoints=wp, scenes=scenes, episodes_per_scene=eps, seed=seed), indent=2))
env = environment(root)
SH = Path('/dev/shm/proxy/scratch')
for _n, _sub in [('TMPDIR', 'tmp'), ('CONTA_CACHE', 'assets'), ('XDG_CACHE_HOME', 'xdg')]:
    (SH / _sub).mkdir(parents=True, exist_ok=True); env[_n] = str(SH / _sub)
env['CONTA_SEARCH_PATHS'] = env.get('CONTA_SEARCH_PATHS', '') + os.pathsep + str(SH / 'assets')
env['COMPILER_PATH'] = '/usr/bin'; env['VIOBENCH_CACHE'] = '/var/tmp/realism-94445/enc/cache/vcache'
env['VIOBENCH_SPOOL'] = os.environ.get('GEN_SPOOL', str(root / 'scratch' / 'spool'))
P = '/var/tmp/novel-approaches-94445/private'
code = ('import sys; from pathlib import Path; sys.path.insert(0, ' + repr(P) + '); ' + ('from real_camera import real_camera as blur_camera; ' if os.environ.get('GEN_CAMERA') == 'real' else 'from blur_camera import blur_camera; ') + 'from viobench.tools.datasets.generate import simulation; import hyperlux; simulation.CATALOGS["hssd-val"] = lambda: simulation._catalog_scenes(hyperlux.datasets.hssd.Val43()); simulation.episodes_from_arguments.__defaults__ = (blur_camera, "sim"); _sr = simulation.scene_references; simulation.scene_references = lambda names, catalogs=simulation.CATALOGS: ({Path(n).stem: n for n in names} if all(n.endswith(".glb") for n in names) else _sr(names, catalogs)); '
        f'simulation.TEMPLATE = Path({str(tpl)!r}); from viobench.tools.cli import main; sys.exit(main(sys.argv[1:]))')
subprocess.run([sys.executable, '-c', code, 'simulate', '-o', str(out), '--no-video', '--scene-names', *scenes,
                '--episodes', eps, '--seed', seed, '--hover', '0', '--waypoints', str(wp), '--fov', '105', '--fov-range', '30'], env=env, check=True)
