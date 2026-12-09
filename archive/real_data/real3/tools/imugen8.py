"""real3 v8 copy of imugen7.py: IG_YAW=v8 -> autopilot/tracking_v8.h (weave, stops, pace modulation, timed yaw offsets; V8_* env)."""
"""(real3 copy: IG_TIERVALS overrides the tier values; VIOBENCH_CACHE set) IMU + ground-truth only flights (no rendering): agile autopilot, no hover, gyro bias x GB, no wind.
usage: imugen.py OUTDIR TIER GB SEED NFLIGHTS SCENE [--feeds]
Writes OUTDIR/<scene>-<tier>-<seed>-<i>.npz (imu f32 (M,7) delivered rows, gt f32 (N,7) T_c0_ck, ft (N,), cfg json)
and with --feeds also host-replay feeds (config.json, imu.f64, gt.f64, frame_times.f64, shape.txt, sparse frames.g8).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
REPO_DATA = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
sys.path.insert(0, str(REPO_DATA))
from generate import environment
os.environ.update({k: v for k, v in environment(Path('/var/tmp') / f'novel-approaches-{os.getuid()}').items()
                   if k in ('HYPERLUX_CACHE_DIR', 'CUDA_CACHE_PATH', 'CONTA_SEARCH_PATHS', 'PATH', 'XDG_CACHE_HOME', 'CONTA_CACHE')})
os.environ['VIOBENCH_CACHE'] = '/var/tmp/realism-94445/real3/vcache'
from viobench.tools.datasets.generate import simulation as S
Episode, FrameSequence, regularize = S.Episode, S.FrameSequence, S.regularize
make_config, pinhole_intrinsics, matrix_to_quaternion, abi = S.make_config, S.pinhole_intrinsics, S.matrix_to_quaternion, S.abi

TIERS = {'hard': ("2.0 3.5 4.0 12.0 2.5 1.2 3.0", 200), 'xfast': ("2.5 4.0 6.0 20.0 3.0 2.0 5.0 0.5", 300),
         'med': ("1.0 2.0 2.0 6.0 1.6 0.6 1.5", 120), 'xxfast': ("3.5 6.0 8.0 25.0 3.5 3.0 8.0 0.5", 400),
         'x3fast': ("5.0 8.0 10.0 35.0 4.0 4.0 12.0 0.5", 500),
         'ldef': ("0.45 0.8 0.7 2.0 0.8", 200), 'lfast': ("0.8 1.5 1.5 4.0 1.2", 200)}
NAMES = ["CRUISE_SPEED_MIN", "CRUISE_SPEED_MAX", "MAX_ACCELERATION", "MAX_JERK", "MAX_YAW_RATE", "PHASE_ACCELERATION",
         "PHASE_JERK", "TRACKING_MARGIN"]
out, tier, gb, seed, nfl, scene = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
feeds = False   # host-replay feeds are made on demand from the npz (py/mkfeed.py)
INST = int(os.environ.get('IG_INST', '8')); MOUNT = int(os.environ.get('IG_MOUNT', '1'))
out = Path(out); out.mkdir(parents=True, exist_ok=True)
vals, wp = TIERS.get(tier, ('', 200)); vals = [float(v) for v in (os.environ.get('IG_TIERVALS') or vals).split()]
text = S.TEMPLATE.read_text()
anchor = "static constexpr TI INITIALIZATION_HOLD_STEPS = @HOLD_STEPS@;"
old_spec = "    struct SPEC: hyperdrone::presets::X500FPVIMU<T, TI> {"
DYN = f"""
    struct DYN: hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI> {{
        using BASE = hyperdrone::presets::x500_fpv_imu::DynamicsStaticParameters<T, TI>;
        using PT = typename BASE::PARAMETERS_TYPE;
        static constexpr typename PT::IMU imu = {{
                {{{{ {{0, (T)0.28}}, {{(T)0.2, (T)0, (T)0.001}} }}}},
                {{{{ {{0, (T)0.07}}, {{(T)(0.02 * {gb}), (T)0, (T)0.0006}} }}}}
        }};
        static constexpr typename PT::Disturbances disturbances = {{{{0, (T){os.environ.get('IG_WIND', '0')}}}, {{0, 0}}}};
        static constexpr PT PARAMETER_VALUES = {{{{{{BASE::dynamics, BASE::integration, BASE::mdp}}, imu}}, disturbances}};
    }};
    struct SPEC: hyperdrone::Specification<T, TI, DYN> {{
        static constexpr TI MAX_ENTITY_SLOTS_PER_INSTANCE = 8;"""
assert anchor in text and text.count(old_spec) == 1
text = text.replace(old_spec, DYN)
text = text.replace(anchor, anchor + "".join(f"\n        static constexpr T {n} = {v!r};" for n, v in zip(NAMES, vals)))
extra = [kv.split('=') for kv in os.environ.get('IG_EXTRA', '').split(';') if kv.strip()]   # e.g. CONNECTION_DISTANCE=8.0
text = text.replace(anchor, anchor + "".join(f"\n        static constexpr {'TI' if v.strip().isdigit() else 'T'} {n.strip()} = {v.strip()};" for n, v in extra))
yawm = os.environ.get('IG_YAW', '')   # "SEG,SPIN": decoupled yaw autopilot (autopilot/tracking_yaw.h)
if yawm == 'v8':   # real3 v8 autopilot: knobs at run time from V8_* environment variables (autopilot/tracking_v8.h)
    inc = "#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/operations_cpu.h>"
    assert text.count(inc) == 1
    text = text.replace(inc, "#include \"/var/tmp/realism-94445/real3/autopilot/tracking_v8.h\"\n" + inc)
elif yawm:
    seg, spin = (float(v) for v in yawm.split(','))
    inc = "#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/operations_cpu.h>"
    assert text.count(inc) == 1
    text = text.replace(inc, f"#define VIOL_YAW_SEG {seg!r}\n#define VIOL_YAW_SPIN {spin!r}\n#include \"/var/tmp/realism-94445/learnprior/autopilot/tracking_yaw.h\"\n" + inc)
assert "static constexpr TI FRAME_STRIDE = 1;" in text
text = text.replace("static constexpr TI FRAME_STRIDE = 1;", "static constexpr TI FRAME_STRIDE = 1000000;")   # never render
tpl = out / f'.tpl-{tier}-{gb}-{os.environ.get("IG_WIND","0")}-{yawm.replace(",","_")}-{abs(hash(os.environ.get("IG_EXTRA","")))}.h.in'; tpl.write_text(text)
S.TEMPLATE = tpl
sim = S.SimConfig(width=640, height=480, instances=INST, waypoints=wp, fov_range=30.0, hold_seconds=float(os.environ.get('IG_HOLD', '0')), fov=105.0)
refs = {Path(scene).stem: scene} if scene.endswith('.glb') else S.scene_references([scene])
import hyperdrone
header = sim.render_header(200.0)
name, ref = next(iter(refs.items()))
env = hyperdrone.HyperDrone([ref], config=hyperdrone.Config(num_worlds=1, spec_header=str(header)), seed=seed,
                            parameters={"cameras": {"camera0": {"fov": sim.fov}}})
dt = 1.0 / round(1.0 / float(env.dt)); steps = sim.step_count(1 / dt); frame_every = 10
layout = env.observation_layout_privileged; li = env.observation_layout_imu
blk = lambda v, lay, n: S._block(v, lay, n)
written, rounds = 0, 0
while written < nfl and rounds < 4:
    rounds += 1
    t0 = time.perf_counter()
    env.reset(np.ones(INST, dtype=bool))
    params = env.instance_parameters()
    st = env.observe_privileged()
    gt = [np.column_stack([np.zeros(INST), blk(st, layout, "position"), matrix_to_quaternion(blk(st, layout, "orientation_rotation_matrix").reshape(-1, 3, 3))])]
    imu = []; ft = []; term = np.zeros(INST, bool)
    for step in range(steps):
        if step % frame_every == frame_every - 1:
            ft.append(step * dt)
        env.step()
        smp = env.observe_imu()
        imu.append(np.column_stack([np.full(INST, (step + 1) * dt), blk(smp, li, "accelerometer"), blk(smp, li, "gyroscope")]))
        st = env.observe_privileged()
        gt.append(np.column_stack([np.full(INST, (step + 1) * dt), blk(st, layout, "position"), matrix_to_quaternion(blk(st, layout, "orientation_rotation_matrix").reshape(-1, 3, 3))]))
        term |= env.terminated()
    el = time.perf_counter() - t0
    imu = np.stack(imu); gt = np.stack(gt); ft = np.asarray(ft)
    print(f'{name} {tier} round {rounds}: {steps}x{INST} in {el:.1f}s ({steps*INST/el:.0f} steps/s), crashed {int(term.sum())}', flush=True)
    for k in range(INST):
        if term[k] or written >= nfl:
            continue
        front = params[k]["cameras"].get("front") or next(iter(params[k]["cameras"].values()))
        fov = float(front["fov"]); Tbc0 = S.mount_to_body_camera(front["mount"])
        # randomised camera mount (no rendering, so only T_body_camera and the camera-frame ground truth change):
        # pitch U(-20,20) deg, roll/yaw U(-5,5) deg about body axes, position offset U(-5,5) cm per axis
        mr = np.random.default_rng([seed, k, rounds, 4242])
        ang = np.radians([mr.uniform(-5, 5), mr.uniform(-20, 20), mr.uniform(-5, 5)]) if MOUNT else np.zeros(3)
        cx, sx = np.cos(ang[0]), np.sin(ang[0]); cy, sy = np.cos(ang[1]), np.sin(ang[1]); cz, sz = np.cos(ang[2]), np.sin(ang[2])
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        Tbc = Tbc0.copy(); Tbc[:3, :3] = Rz @ Ry @ Rx @ Tbc0[:3, :3]
        if MOUNT: Tbc[:3, 3] = Tbc0[:3, 3] + mr.uniform(-0.05, 0.05, 3)
        cfg = make_config(width=sim.width, height=sim.height, channels=abi.CHANNELS, frame_rate_hz=20.0, num_frames=len(ft),
                          hover_seconds=float(os.environ.get('IG_HOLD', '0')), T_body_camera=Tbc, intrinsics=pinhole_intrinsics(sim.width, sim.height, fov), episode_name=name)
        cfg["camera"]["horizontal_fov_degrees"] = fov
        fs = FrameSequence(lambda i: np.zeros((480, 640, 3), np.uint8), len(ft), (480, 640, 3))
        ep = regularize(Episode(name=name, config=cfg, frame_times=ft.copy(), frames=fs, imu=imu[:, k, :], ground_truth=gt[:, k, :],
                                T_body_camera=Tbc, meta={}))
        gcfg, _ = ep.adapt((320, 240))
        dimu = ep.delivered_imu(); grel = ep.ground_truth_relative()
        gtb = ep.camera_poses_world()   # world camera poses at frame times; body = cam @ inv(Tbc)
        stem = f'{name}-{os.environ.get("IG_CFG", tier)}-{seed}-{written:02d}'
        np.savez(out / f'{stem}.npz', imu16=dimu[:, 1:7].astype(np.float16), t0=dimu[0, 0], gt=grel.astype(np.float32), ft=ep.frame_times,
                 cfg=json.dumps(gcfg), tier=tier, scene=name, Tbc=Tbc, Tbc0=Tbc0, mount=ang, camw=np.asarray(gtb, np.float32), vmax=vals)
        if feeds:
            d = Path("/var/tmp/realism-94445/learnprior/feeds") / out.name / stem; d.mkdir(parents=True, exist_ok=True)
            (d / 'config.json').write_text(json.dumps(gcfg))
            np.asarray(ep.frame_times, '<f8').tofile(d / 'frame_times.f64')
            np.ascontiguousarray(dimu, '<f8').tofile(d / 'imu.f64'); np.ascontiguousarray(grel, '<f8').tofile(d / 'gt.f64')
            (d / 'shape.txt').write_text(f"{ep.num_frames} 240 320 3 {len(dimu)}\n")
            with open(d / 'frames.g8', 'wb') as f:
                f.truncate(ep.num_frames * 240 * 320)
        written += 1
env.close()
print(f'DONE {name} {tier} {written}', flush=True)
