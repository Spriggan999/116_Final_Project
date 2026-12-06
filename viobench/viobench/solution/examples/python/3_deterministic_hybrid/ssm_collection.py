"""Reuse 1_generative_ssm.collect_round at 20 Hz, without PNG spooling."""
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import numpy as np

from viobench.tools.abi.config import make_config,pinhole_intrinsics
from viobench.tools.datasets.episode import Episode
from viobench.tools.datasets.generate.simulation import mount_to_body_camera
from viobench.tools.datasets.regularize import regularize
from viobench.tools.geometry import matrix_to_quaternion


def load_collector():
    import sys
    directory=Path(__file__).resolve().parent.parent/'1_generative_ssm'
    # collect.py imports its scene catalog; use the existing implementation directly.
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location('hybrid_ssm_collector',directory/'collect.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.collect_round


def cadence_header(sim,rate=200.):
    path=sim.render_header(rate);text=path.read_text()
    anchor='static constexpr TI FRAME_STRIDE = 1;'
    if text.count(anchor)!=1:raise ValueError('Unexpected benchmark capture cadence')
    text=text.replace(anchor,f'static constexpr TI FRAME_STRIDE = {round(rate/sim.frame_rate_hz)};')
    path=path.parent/f'ssm-{hashlib.sha256(text.encode()).hexdigest()[:16]}.h'
    if not path.exists() or path.read_text()!=text:path.write_text(text)
    return path


def episodes_ssm(sim,scenes,episodes,seed,camera,name):
    from hyperdrone import HyperDrone,Config
    collect_round=load_collector()
    for scene_name,reference in scenes.items():
        env=HyperDrone([reference],config=Config(num_worlds=1,spec_header=str(cadence_header(sim))),
                      seed=seed,parameters={'cameras':{'camera0':{'fov':sim.fov}}})
        written=flown=0
        try:
            dt=float(env.dt);rate=float(round(1/dt));dt=1/rate
            if abs(rate-200)>1e-6:raise ValueError('Expected 200 Hz IMU')
            steps=sim.step_count(rate)
            while written<episodes:
                if flown>=3*episodes:raise RuntimeError(f'{scene_name}: too many crashed flights')
                records=collect_round(env,steps)
                parameters=env.instance_parameters()
                for slot,record in enumerate(records):
                    flown+=1
                    if record is None or len(record['state'])!=steps:continue
                    if written>=episodes:break
                    front=parameters[slot]['cameras'].get('front') or next(iter(parameters[slot]['cameras'].values()))
                    mount=mount_to_body_camera(front['mount']);fov=float(front['fov'])
                    times=np.arange(steps)*dt
                    state=record['state'];imu=np.asarray(record['imu'],np.float64).copy()
                    # Recorder's first placeholder is zero; seed the leading window
                    # with the first real sensor sample, as regularize does elsewhere.
                    imu[0]=imu[1]
                    config=make_config(channels=3,num_frames=len(record['camera']),frame_rate_hz=sim.frame_rate_hz,
                        T_body_camera=mount,intrinsics=pinhole_intrinsics(sim.width,sim.height,fov),
                        episode_name=f'{name}-{scene_name}-{written:04d}')
                    config['camera']['horizontal_fov_degrees']=fov
                    config['episode']['exposure_seconds']=dt
                    rng=np.random.default_rng([seed,written]);_,develop,photo_meta=camera(rng,rate)
                    images=record['camera']
                    for index in range(len(images)):
                        images[index]=develop(images[index:index+1].astype(np.float32)/255,rng)
                    truth=np.column_stack([times,state[:,:3],matrix_to_quaternion(state[:,3:12].reshape(-1,3,3))])
                    ep=Episode(config['episode']['name'],config,record['camera_ticks']*dt,images,
                        np.column_stack([times,imu]),truth,mount,
                        meta=dict(source='1_generative_ssm.collect_round',scene=scene_name,seed=seed,instance=slot,
                                  sim=dict(duration_seconds=sim.duration_seconds,frame_rate_hz=sim.frame_rate_hz,
                                           fov=sim.fov,fov_range=sim.fov_range,motion=sim.motion),**photo_meta))
                    yield regularize(ep)
                    written+=1
        finally:env.close()
