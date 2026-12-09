"""agile no-hover episodes (stage-2 trajectory settings), FoV U(75,135), motion blur U(0,50ms).
usage: gen_agile.py NAME TIER GYRO_BIAS_SCALE SEED EPISODES_PER_SCENE SCENE...
"""
import json, os, subprocess, sys
from pathlib import Path
REPO_DATA = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
sys.path.insert(0, str(REPO_DATA))
from generate import environment
from viobench.tools.datasets.generate import simulation
TIERS = {'hard': ("2.0 3.5 4.0 12.0 2.5 1.2 3.0", 200), 'xfast': ("2.5 4.0 6.0 20.0 3.0 2.0 5.0 0.5", 300),
         'med': ("1.0 2.0 2.0 6.0 1.6 0.6 1.5", 120), 'xxfast': ("3.5 6.0 8.0 25.0 3.5 3.0 8.0 0.5", 400)}
NAMES = ["CRUISE_SPEED_MIN", "CRUISE_SPEED_MAX", "MAX_ACCELERATION", "MAX_JERK", "MAX_YAW_RATE", "PHASE_ACCELERATION",
         "PHASE_JERK", "TRACKING_MARGIN"]
name, tier, gb, seed, eps, scenes = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:]
root = Path('/var/tmp') / f'novel-approaches-{os.getuid()}'
out_root = Path(os.environ.get('GEN_OUT_ROOT', str(root / 'episodes')))
out = out_root / name
out.mkdir(parents=True, exist_ok=True)
vals, wp = TIERS[tier]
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
                {{{{ {{0, (T)0.28}}, {{(T)0.2, (T)0, (T)0.001}} }}}},
                {{{{ {{0, (T)0.07}}, {{(T)(0.02 * {gb}), (T)0, (T)0.0006}} }}}}
        }};
        static constexpr typename PT::Disturbances disturbances = {{{{0, (T)0}}, {{0, 0}}}};
        static constexpr PT PARAMETER_VALUES = {{{{{{BASE::dynamics, BASE::integration, BASE::mdp}}, imu}}, disturbances}};
    }};
    struct SPEC: hyperdrone::Specification<T, TI, DYN> {{
        static constexpr TI MAX_ENTITY_SLOTS_PER_INSTANCE = 8;"""
text = text.replace(old_spec, DYN)
text = text.replace(anchor, anchor + "".join(f"\n        static constexpr T {n} = {v!r};" for n, v in zip(NAMES, vals)))
tpl = out / 'hyperdrone_world.h.in'
tpl.write_text(text)
(out / 'generation.json').write_text(json.dumps(dict(tier=tier, autopilot=vals, gyro_bias_scale=gb, imu_noise=1, wind=0,
                                                     hover=0, waypoints=wp, scenes=scenes, episodes_per_scene=eps, seed=seed), indent=2))
env = environment(root)
env['VIOBENCH_SPOOL'] = os.environ.get('GEN_SPOOL', str(root / 'scratch' / 'spool'))
P = str(Path(__file__).resolve().parent)
code = ('import sys; from pathlib import Path; sys.path.insert(0, ' + repr(P) + '); from blur_camera import blur_camera; from viobench.tools.datasets.generate import simulation; simulation.episodes_from_arguments.__defaults__ = (blur_camera, "sim"); '
        f'simulation.TEMPLATE = Path({str(tpl)!r}); from viobench.tools.cli import main; sys.exit(main(sys.argv[1:]))')
subprocess.run([sys.executable, '-c', code, 'simulate', '-o', str(out), '--no-video', '--scene-names', *scenes,
                '--episodes', eps, '--seed', seed, '--hover', '0', '--waypoints', str(wp), '--fov', '105', '--fov-range', '30'], env=env, check=True)
