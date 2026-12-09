"""enc/tools/gen_dense.py (encdata): dense-label clip generator on HyperDrone. Modelled on real3/tools/gen_v8.py (copy in
enc/tools/ref), but drives the environment directly instead of `viobench simulate`:
  * the world header gets CAMERA_OUTPUTS = RGB + Depth + Normals + Segmentation(instance) + Segmentation(semantic) +
    Flow(forward) + FlowStatus(forward), and FRAME_STRIDE = 10 (one capture per 20 Hz frame, so the renderer's
    "previous instant" is the previous frame and the forward flow is the 50 ms frame-to-frame flow);
  * frames are sharp single-instant renders (labels are exact for them); blur / sensor effects are loader augmentation;
  * output = shards of 5-frame clips (enc/lib/shardio.py, enc/FORMAT.md).

usage: gen_dense.py --out DIR --source NAME --domain room|warehouse|forest --scene SCENE [--scene ...]
          [--tier v8m] [--yaw v8|''] [--seed S] [--flights 8] [--rounds 1] [--dur 60] [--fov 122.5] [--fovr 12.5]
          [--res 320x240] [--aa 1] [--clip 5] [--period 8] [--extra "CONNECTION_DISTANCE=4.0"]
SCENE: a .glb path, 'hssd-train:<name or index>', 'hssd-val:<...>', or 'procthor:<name>'.  V8_* environment variables are
the v8 autopilot's run-time knobs (all zero = the original nose-first autopilot).
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ENC = Path('/var/tmp/realism-94445/enc')
REPO_DATA = Path('/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/data')
TIERS = {'v8m': ("0.7 1.8 2.5 8.0 0.3 1.5 3.0 0.5", 400), 'real': ("0.6 1.6 1.5 4.0 0.6 1.0 2.0 0.5", 200),
         'task': ("0.45 0.8 0.7 2.0 0.8 1.2 3.0 0.5", 200),      # the public task's default level (slow, nose-first)
         'fast': ("1.2 2.8 3.0 8.0 0.9 2.0 5.0 0.5", 250),
         'host': ("0.8 1.5 2.0 6.0 0.6 1.5 3.0 0.5", 300),
         's3hard': ("2.0 3.5 4.0 12.0 2.5 1.2 3.0 0.5", 200), 's3xfast': ("2.5 4.0 6.0 20.0 3.0 2.0 5.0 0.5", 300)}
NAMES = ["CRUISE_SPEED_MIN", "CRUISE_SPEED_MAX", "MAX_ACCELERATION", "MAX_JERK", "MAX_YAW_RATE", "PHASE_ACCELERATION", "PHASE_JERK", "TRACKING_MARGIN"]
OUTPUTS = """
        using CAMERA_OUTPUTS = hyperdrone::CameraOutputs<rl_tools::hyperlux::outputs::List<
            rl_tools::hyperlux::outputs::RGB<rl_tools::hyperlux::outputs::format::Float32>,
            rl_tools::hyperlux::outputs::Probes,
            rl_tools::hyperlux::outputs::Depth<>,
            rl_tools::hyperlux::outputs::Normals<>,
            rl_tools::hyperlux::outputs::Segmentation<rl_tools::hyperlux::outputs::format::UInt32, rl_tools::hyperlux::outputs::labels::Instance>,
            rl_tools::hyperlux::outputs::Segmentation<rl_tools::hyperlux::outputs::format::UInt32, rl_tools::hyperlux::outputs::labels::Semantic>,
            rl_tools::hyperlux::outputs::Flow<rl_tools::hyperlux::outputs::direction::Forward>,
            rl_tools::hyperlux::outputs::FlowStatus<rl_tools::hyperlux::outputs::direction::Forward>>>;"""


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True); p.add_argument('--source', required=True); p.add_argument('--domain', required=True)
    p.add_argument('--scene', action='append', required=True)
    p.add_argument('--tier', default='v8m'); p.add_argument('--yaw', default='v8'); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--flights', type=int, default=8); p.add_argument('--rounds', type=int, default=1); p.add_argument('--dur', type=float, default=60.0)
    p.add_argument('--purge', action='store_true', help='delete catalog scene blobs this run downloaded, after rendering (disk)')
    p.add_argument('--expo', default='', help='LO,HI: per-flight exposure gain (linear light), log-uniform; empty = none')
    p.add_argument('--fov', type=float, default=122.5); p.add_argument('--fovr', type=float, default=12.5)
    p.add_argument('--res', default='320x240'); p.add_argument('--aa', type=int, default=1)
    p.add_argument('--clip', type=int, default=5); p.add_argument('--period', type=int, default=8)
    p.add_argument('--extra', default=''); p.add_argument('--stride', type=int, default=10); p.add_argument('--tag', default='')
    p.add_argument('--per-shard', type=int, default=64); p.add_argument('--dump', default='', help='also dump raw float arrays of the first clips here (verification)')
    return p.parse_args()


def make_header(a, template_text):
    """The world header: gen_v8.py's edits (dynamics/IMU struct, autopilot tier, v8 autopilot include) + dense outputs."""
    w, h = (int(v) for v in a.res.split('x'))
    text = template_text
    vals, wp = TIERS[a.tier]
    vals = [float(v) for v in vals.split()]
    anchor = "static constexpr TI INITIALIZATION_HOLD_STEPS = @HOLD_STEPS@;"
    old_spec = "    struct SPEC: hyperdrone::presets::X500FPVIMU<T, TI> {"
    assert anchor in text and text.count(old_spec) == 1
    text = text.replace(old_spec, old_spec + "\n        static constexpr TI MAX_ENTITY_SLOTS_PER_INSTANCE = 8;" + OUTPUTS)
    text = text.replace(anchor, anchor + "".join(f"\n        static constexpr T {n} = {v!r};" for n, v in zip(NAMES, vals)))
    extra = [kv.split('=') for kv in a.extra.split(';') if kv.strip()]
    text = text.replace(anchor, anchor + "".join(f"\n        static constexpr {'TI' if v.strip().isdigit() else 'T'} {n.strip()} = {v.strip()};" for n, v in extra))
    old = "static constexpr TI FRAME_STRIDE = 1;"
    assert text.count(old) == 1
    text = text.replace(old, f"static constexpr TI FRAME_STRIDE = {a.stride};")
    if a.aa > 1:
        text = text.replace("static constexpr bool ENABLE_ANTI_ALIASING = false;", "static constexpr bool ENABLE_ANTI_ALIASING = true;")
        text = text.replace("static constexpr TI ANTI_ALIASING_GRID_SIZE = 1;", f"static constexpr TI ANTI_ALIASING_GRID_SIZE = {a.aa};")
    if a.yaw == 'v8':
        inc = "#include <rl_tools/rl/environments/hyperdrone/tasks/visual_inertial_localization/operations_cpu.h>"
        assert text.count(inc) == 1
        text = text.replace(inc, f"#include \"{ENC}/tools/ref/tracking_v8.h\"\n" + inc)
    for key, value in {"INSTANCES": a.flights, "WIDTH": w, "HEIGHT": h, "FOV_RANGE": repr(float(a.fovr)), "HOLD_STEPS": 0, "WAYPOINTS": wp}.items():
        text = text.replace(f"@{key}@", str(value))
    assert "@" not in text
    d = ENC / 'cache' / 'headers'; d.mkdir(parents=True, exist_ok=True)
    path = d / f'dense_world-{hashlib.sha256(text.encode()).hexdigest()[:12]}.h'
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path


def glb_semantics(path):
    """Our generated GLB scenes carry no semantic taxonomy; the renderer's instance id is the GLB node index, and the
    material name of the node's mesh names what it is. Returns (lut uint16 [node] -> class index, {index: name})."""
    import json as _json, struct, re
    import numpy as np
    with open(path, 'rb') as f:
        f.read(12); clen, _ = struct.unpack('<II', f.read(8)); g = _json.loads(f.read(clen))
    mats = [m.get('name', '') for m in g.get('materials', [])]
    names = []
    for n in g['nodes']:
        if 'mesh' not in n:
            names.append('nomesh:' + n.get('name', '')); continue
        prims = g['meshes'][n['mesh']]['primitives']
        ms = [mats[q['material']] for q in prims if 'material' in q]
        nm = ms[0] if ms else (n.get('name') or 'unnamed')
        names.append(re.sub(r'\d+$', '', nm.lower()) or 'unnamed')
    uniq = sorted(set(names))
    lut = np.array([uniq.index(nm) for nm in names], np.uint16)
    return lut, {i: nm for i, nm in enumerate(uniq)}


def resolve_scene(spec):
    if spec.endswith('.glb'):
        return Path(spec).stem, spec
    import hyperlux
    from viobench.tools.datasets.generate import simulation
    kind, _, name = spec.partition(':')
    cat = {'hssd-train': lambda: hyperlux.datasets.hssd.Train125(), 'hssd-val': lambda: hyperlux.datasets.hssd.Val43(),
           'procthor': lambda: hyperlux.datasets.procthor.Train200()}[kind]()
    scenes = simulation._catalog_scenes(cat)
    if name.isdigit() and name not in scenes:
        name = list(scenes)[int(name)]
    return name, scenes[name]


def main():
    a = parse()
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(ENC / 'lib'))
    import shardio
    import hyperdrone
    from hyperlux.camera import Depth, Normals, Segmentation, Flow, FlowStatus
    from viobench.tools.datasets.generate import simulation
    header = make_header(a, simulation.TEMPLATE.read_text())
    w, h = (int(v) for v in a.res.split('x'))
    pool = ThreadPoolExecutor(8)
    knobs = {k: v for k, v in os.environ.items() if k.startswith('V8_')}
    # catalog scenes (HSSD: 85-310 MB each) are fetched one scene ahead in a background thread and deleted after use (--purge)
    resolved = [resolve_scene(sp) for sp in a.scene]
    fetcher = ThreadPoolExecutor(1); fetched = {}

    def fetch(i):
        if i < len(resolved) and i not in fetched and str(resolved[i][1]).startswith('conta:'):
            ref = resolved[i][1]; blob = Path(os.environ.get('CONTA_CACHE', '')) / ref.split(':', 1)[1]
            fetched[i] = (blob, blob.exists(), fetcher.submit(lambda: __import__('conta').resolve(ref)))

    total_clips = 0
    for si, scene_spec in enumerate(a.scene):
        scene, reference = resolved[si]
        fetch(si); fetch(si + 1)
        if si in fetched:
            try:
                fetched[si][2].result()
            except Exception as e:  # noqa: BLE001
                print(f'[{scene}] prefetch failed ({e}); the environment will fetch it', flush=True)
        t0 = time.time()
        try:
            env = None
            total_clips += render_scene(a, header, scene_spec, scene, reference, pool, knobs, w, h, t0) or 0
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            print(f'[{scene}] FAILED: {e}', flush=True)
        if a.purge and si in fetched and not fetched[si][1]:
            fetched[si][0].unlink(missing_ok=True)
    if total_clips == 0:   # 2026-12-05: a build failure used to exit 0 (false 'ok' render calls)
        print('NO CLIPS WRITTEN', flush=True); sys.exit(3)


def render_scene(a, header, scene_spec, scene, reference, pool, knobs, w, h, t0):
    import numpy as np
    import shardio
    import hyperdrone
    from hyperlux.camera import Depth, Normals, Segmentation, Flow, FlowStatus
    from viobench.tools.datasets.generate import simulation
    if True:
        env = hyperdrone.HyperDrone([reference], config=hyperdrone.Config(num_worlds=1, spec_header=str(header)), seed=a.seed,
                                   parameters={"cameras": {"camera0": {"fov": a.fov}}})
        imu_rate = float(round(1.0 / float(env.dt))); dt = 1.0 / imu_rate
        total = env.total_instances
        layout = env.observation_layout_privileged
        blk = lambda vec, name: vec[:, slice(*(lambda o_s: (o_s[0], o_s[0] + o_s[1]))(layout.blocks.get(name, simulation.BLOCKS[name])))]
        try:
            sem_names = {int(k): str(v) for k, v in dict(env.segmentation_classes).items()}
            taxonomy = str(env.segmentation_taxonomy)
        except Exception as e:  # noqa: BLE001
            sem_names, taxonomy = {}, f'error {e}'
        glb_lut = None
        if scene_spec.endswith('.glb'):
            glb_lut, sem_names = glb_semantics(scene_spec); taxonomy = 'glb-material'
        print(f'[{scene}] env ready in {time.time() - t0:.0f}s: instances {total}, imu {imu_rate} Hz, outputs {[type(o).__name__ for o in env.outputs]}, '
              f'taxonomy {taxonomy!r} with {len(sem_names)} classes', flush=True)
        O = env.outputs
        print({type(o).__name__ + str(getattr(o, 'labels', '')): (O[o].layout.shape, O[o].layout.dtype) for o in O if type(o).__name__ != 'Probes'}, flush=True)
        o_depth, o_nrm = O[Depth()], O[Normals()]
        o_inst, o_sem = O[Segmentation(labels="instance")], O[Segmentation(labels="semantic")]
        o_flow, o_fst = O[Flow(direction="forward")], O[FlowStatus(direction="forward")]
        tag = a.tag or f's{a.seed}'
        writer = shardio.ShardWriter(a.out, f'{a.source}-{scene}-{tag}', a.per_shard)
        n_frames = int(round(a.dur * imu_rate / a.stride))
        n_clips = 0
        for rnd in range(a.rounds):
            seed = a.seed + rnd
            if rnd:
                pass   # consecutive resets draw new routes from the environment's own generator
            t_r = time.time(); env.reset(np.ones(total, dtype=bool)); t_reset = time.time() - t_r
            params = env.instance_parameters()
            fovs = [float((p["cameras"].get("front") or next(iter(p["cameras"].values())))["fov"]) for p in params]
            T_bc = [simulation.mount_to_body_camera((p["cameras"].get("front") or next(iter(p["cameras"].values())))["mount"]) for p in params]
            terminated = np.zeros(total, bool); term_frame = np.full(total, 10 ** 9)
            # poses are in a flight-local world frame (origin and yaw of the spawn); the renderer's normals are in the SCENE frame:
            # n_local = Rz(scene_yaw)^T n_scene (checked against depth-derived normals: median 0.01 deg)
            spawns = env.spawn_points()
            R_sl = []
            for sp in spawns:
                cy, sy = sp['scene_yaw']
                R_sl.append(np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32))
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            focals = [w / (2.0 * np.tan(np.radians(fv) / 2.0)) for fv in fovs]
            rays_all = [np.stack([(uu - (w / 2.0 - 0.5)) / fc, (vv - (h / 2.0 - 0.5)) / fc, np.ones_like(uu)], -1).reshape(-1, 3).astype(np.float32) for fc in focals]
            clips = [None] * total   # per instance: dict of lists for the clip being recorded
            if a.expo:                                            # per-flight exposure (dim / bright rooms): gain in linear light
                lo, hi = (float(v) for v in a.expo.split(','))
                expo = np.exp(np.random.default_rng([a.seed, rnd, 77]).uniform(np.log(lo), np.log(hi), total)).astype(np.float32)
            else:
                expo = np.ones(total, np.float32)
            done = [[] for _ in range(total)]
            traj = [[] for _ in range(total)]
            started = time.perf_counter()
            for f in range(n_frames):
                k = (f - 2) % a.period if f >= 2 else -1          # position inside the clip window (first clip starts at frame 2)
                rgbf = env.frames()                               # triggers the capture at the pre-step state (time f * stride * dt)
                state = env.observe_privileged()
                pos = blk(state, "position"); Rwb = blk(state, "orientation_rotation_matrix").reshape(-1, 3, 3)
                if 0 <= k < a.clip:
                    rgbf = np.asarray(rgbf).reshape(total, h, w, 3)
                    if a.expo:
                        x = np.clip(rgbf, 0, 1); lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * expo[:, None, None, None]
                        lin = np.clip(lin, 0, 1); rgbf = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
                    rgb = np.clip(np.rint(rgbf * 255.0), 0, 255).astype(np.uint8)
                    depth = o_depth.read()[:, 0]; nrm = o_nrm.read()[:, 0]; inst = o_inst.read()[:, 0]; sem = o_sem.read()[:, 0]
                    if k >= 1:
                        flow = o_flow.read()[:, 0]; fst = o_fst.read()[:, 0]
                    for i in range(total):
                        if terminated[i]:
                            clips[i] = None; continue
                        T_wb = np.eye(4); T_wb[:3, :3] = Rwb[i]; T_wb[:3, 3] = pos[i]
                        T_wc = T_wb @ T_bc[i]; rays = rays_all[i]
                        if k == 0:
                            clips[i] = dict(f0=f, rgb=[], depth=[], normals=[], sem=[], inst=[], flow=[], fstat=[], T_wc=[], raw=[])
                        c = clips[i]
                        if c is None:
                            continue
                        n_cam = (nrm[i].reshape(-1, 3) @ R_sl[i]) @ T_wc[:3, :3].astype(np.float32)   # scene -> local world -> camera
                        n_cam = np.where((n_cam * rays).sum(-1, keepdims=True) > 0, -n_cam, n_cam)   # asset normals are not always outward: orient towards the camera
                        c['rgb'].append(rgb[i].copy()); c['depth'].append(depth[i].copy()); c['normals'].append(n_cam.reshape(h, w, 3))
                        c['sem'].append(sem[i].copy()); c['inst'].append(inst[i].copy()); c['T_wc'].append(T_wc)
                        if k >= 1:
                            c['flow'].append(flow[i].copy()); c['fstat'].append(fst[i].copy())
                        if k == a.clip - 1:
                            done[i].append(c); clips[i] = None
                for _ in range(a.stride):
                    env.step()
                    newly = env.terminated() & ~terminated
                    term_frame[newly] = f; terminated |= newly
            el = time.perf_counter() - started
            print(f'[{scene}] round {rnd}: {n_frames} frames x {total} flights in {el:.0f}s ({n_frames * total / el:.0f} frames/s), '
                  f'{int(terminated.sum())} crashed (frames {[int(v) for v in term_frame[terminated]]}), reset {t_reset:.0f}s, fov {np.round(fovs, 1).tolist()}', flush=True)
            for i in range(total):
                focal = w / (2.0 * np.tan(np.radians(fovs[i]) / 2.0))
                K = [focal, focal, w / 2.0 - 0.5, h / 2.0 - 0.5]
                for c in done[i]:
                    if c['f0'] + a.clip + 20 > term_frame[i]:      # drop the last second before a crash
                        continue
                    ids = np.unique(np.concatenate([x.ravel() for x in c['inst']]))
                    ids = ids[ids != 0xffffffff]
                    lut = {int(v): j + 1 for j, v in enumerate(ids)}
                    inst16 = [np.vectorize(lambda v: lut.get(int(v), 0), otypes=[np.uint16])(x) if len(lut) else np.zeros(x.shape, np.uint16) for x in c['inst']]
                    if glb_lut is not None:
                        sem16 = [np.where(x < len(glb_lut), glb_lut[np.minimum(x, len(glb_lut) - 1)], 65535).astype(np.uint16) for x in c['inst']]
                    else:
                        sem16 = [np.where(x == 0xffffffff, 65535, np.minimum(x, 65534)).astype(np.uint16) for x in c['sem']]
                    T = np.stack(c['T_wc'])
                    grav = np.stack([Twc[:3, :3].T @ np.array([0.0, 0.0, -1.0]) for Twc in T])
                    stat = np.stack(c['fstat']); fl = np.stack(c['flow'])
                    vmask = stat == 0
                    rec = dict(source=a.source, domain=a.domain, scene=scene, flight=f'{scene}-{tag}-r{rnd}-i{i}', frame0=int(c['f0']), n=a.clip,
                               size=[w, h], K=[[float(v) for v in K]] * a.clip, dt=a.stride * dt, fov=fovs[i],
                               T_w_c=[[float(v) for v in Twc[:3].ravel()] for Twc in T], gravity=[[float(v) for v in g] for g in grav],
                               avail=dict(depth=1, normals=1, flow=1, fstat=1, sem=1, inst=1, pose=1, gravity=1, metric=1), grey=0,
                               flow_src='renderer', scene_yaw=[float(v) for v in spawns[i]['scene_yaw']], scene_translation=[float(v) for v in spawns[i]['scene_translation']], inst_ids=[int(v) for v in ids], sem_names=sem_names, sem_taxonomy=taxonomy,
                               stats=dict(flow_med=float(np.median(np.linalg.norm(fl[vmask], axis=-1))) if vmask.any() else 0.0,
                                          valid_frac=float(vmask.mean()), depth_med=float(np.median(c['depth'][0][np.isfinite(c['depth'][0])])) if np.isfinite(c['depth'][0]).any() else 0.0),
                               gen=dict(tier=a.tier, yaw=a.yaw, knobs=knobs, seed=seed, aa=a.aa, extra=a.extra, exposure=float(expo[i])))
                    if a.dump and n_clips < 16:
                        Path(a.dump).mkdir(parents=True, exist_ok=True)
                        np.savez(Path(a.dump) / f'{a.source}-{scene}-{n_clips:02d}.npz', rgb=np.stack(c['rgb']), depth=np.stack(c['depth']), normals=np.stack(c['normals']),
                                 sem=np.stack(c['sem']), inst=np.stack(c['inst']), flow=fl, fstat=stat, T_wc=T, K=np.array(K), sem_names=json.dumps(sem_names))
                    writer.add(rec, dict(rgb=c['rgb'], depth=c['depth'], normals=c['normals'], sem=sem16, inst=inst16, flow=c['flow'], fstat=c['fstat']), pool)
                    n_clips += 1
        t_c = time.time(); paths = writer.close(); t_w = time.time() - t_c
        env.close(); print(f'[{scene}] timing: last reset {t_reset:.1f}s, writer close {t_w:.1f}s, env close {time.time() - t_c - t_w:.1f}s', flush=True)
        print(f'[{scene}] wrote {n_clips} clips in {len(paths)} shards under {a.out} ({time.time() - t0:.0f}s total)', flush=True)
        return n_clips


if __name__ == '__main__':
    if os.environ.get('GEN_DENSE_CHILD') != '1':
        sys.path.insert(0, str(REPO_DATA))
        from generate import environment
        env = environment(Path('/var/tmp') / f'novel-approaches-{os.getuid()}')
        env['VIOBENCH_CACHE'] = str(ENC / 'cache' / 'vcache'); env['GEN_DENSE_CHILD'] = '1'
        # 2026-12-05: conda's ld (first on PATH for nvcc) cannot link against the system libc; make gcc (also under nvcc) use /usr/bin/ld
        env['COMPILER_PATH'] = '/usr/bin'   # gcc/nvcc's collect2 looks for ld here before PATH
        env['PYTHONPATH'] = str(ENC / 'pydeps') + os.pathsep + env.get('PYTHONPATH', '')   # fixed numpy first
        for name in ('CMAKE_BUILD_PARALLEL_LEVEL', 'MAX_JOBS', 'HYPERLUX_BUILD_JOBS'):
            env[name] = os.environ.get('GEN_BUILD_JOBS', '6')
        sys.exit(subprocess.run([sys.executable, __file__, *sys.argv[1:]], env=env).returncode)
    main()
