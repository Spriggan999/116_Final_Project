"""One varied fixed dataset for lite confidence + normal translation scale.

GPU renders each flight once. Both native baselines receive the same augmented
observations, with their own independent states, features and ground-truth labels.
"""
import argparse
from dataclasses import dataclass,asdict,replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

import train_fresh as common
from train import fit,sha
from viobench.tools.datasets.generate.simulation import SimConfig,simulate

HERE=Path(__file__).resolve().parent
TARGETS={'lite_confidence':('lite','measurement_confidence'),
         'normal_scale':('full','translation_scale')}
# Physical task parameters supported by the installed HyperDrone specification.
MOTIONS={'slow':(.25,.45,.35,.4),'nominal':(.45,.8,.7,.8),'fast':(.65,1.,1.,1.1)}
# Each scene receives every condition, preserving a substantial nominal subset.
CONDITIONS=[dict(name='nominal',motion='nominal',fov=120.,fov_range=15.,photometric='clean',imu='clean'),
            dict(name='slow_dim',motion='slow',fov=95.,fov_range=15.,photometric='dim',imu='moderate'),
            dict(name='fast_bright',motion='fast',fov=125.,fov_range=15.,photometric='bright',imu='strong')]


@dataclass(frozen=True)
class CoverageSim(SimConfig):
    motion:str='nominal'
    def render_header(self,imu_rate_hz):
        base=super().render_header(imu_rate_hz)
        text=base.read_text()
        speed_min,speed_max,acceleration,yaw=MOTIONS[self.motion]
        anchor='    };\n    using WORLD = hyperdrone::tasks::visual_inertial_localization::World<TASK_SPEC>;'
        if text.count(anchor)!=1:raise RuntimeError('Generator task-header anchor changed')
        overrides=(f'        static constexpr T CRUISE_SPEED_MIN = {speed_min};\n'
                   f'        static constexpr T CRUISE_SPEED_MAX = {speed_max};\n'
                   f'        static constexpr T MAX_ACCELERATION = {acceleration};\n'
                   f'        static constexpr T MAX_YAW_RATE = {yaw};\n')
        text=text.replace(anchor,overrides+anchor)
        path=base.parent/f'coverage-{hashlib.sha256(text.encode()).hexdigest()[:16]}.h'
        if not path.exists() or path.read_text()!=text:path.write_text(text)
        return path


def photometric_camera(style):
    def factory(rng,imu_rate_hz):
        if style=='clean':
            gain,gamma,offset,noise,blur,flicker=1.,1.,0.,0.,0.,0.
        elif style=='dim':
            gain=float(rng.uniform(.5,.85));gamma=float(rng.uniform(1.,1.4))
            offset=float(rng.uniform(-.04,.01));noise=float(rng.uniform(.002,.012))
            blur=float(rng.uniform(0.,.8));flicker=float(rng.uniform(.02,.10))
        else:
            gain=float(rng.uniform(1.,1.4));gamma=float(rng.uniform(.75,1.1))
            offset=float(rng.uniform(0.,.05));noise=float(rng.uniform(.002,.015))
            blur=float(rng.uniform(0.,1.2));flicker=float(rng.uniform(.02,.12))
        index=0
        def develop(renders,noise_rng):
            nonlocal index
            image=np.asarray(renders[-1],np.float32)
            exposure=gain*(1+flicker*np.sin(index*.13));index+=1
            image=np.maximum(image,0)**gamma*exposure+offset
            if blur>.15:image=cv2.GaussianBlur(image,(0,0),blur)
            if noise:image=image+noise_rng.normal(0,noise,image.shape).astype(np.float32)
            return np.clip(np.rint(image*255),0,255).astype(np.uint8)
        return 1,develop,dict(coverage_photometry=dict(style=style,gain=gain,gamma=gamma,
            offset=offset,noise_std=noise,blur_sigma_px=blur,flicker=flicker))
    return factory


def perturb_imu(ep,level,seed):
    if level=='clean':return ep,dict(level='clean')
    rng=np.random.default_rng(seed);imu=ep.imu.copy()
    # Additional sensor corruption, on top of simulator white noise and bias.
    a_noise,g_noise,a_bias,g_bias=(.08,.008,.06,.004) if level=='moderate' else (.20,.025,.15,.012)
    bias=rng.normal(0,[a_bias]*3+[g_bias]*3)
    noise=rng.normal(0,[a_noise]*3+[g_noise]*3,(len(imu),6))
    dt=np.maximum(np.diff(imu[:,0],prepend=imu[0,0]),0)
    walk=np.cumsum(rng.normal(size=(len(imu),6))*np.sqrt(dt[:,None])*
                   np.array([.002]*3+[.0003]*3),axis=0)
    imu[:,1:]+=bias+noise+walk
    return replace(ep,imu=imu),dict(level=level,additional_accel_noise_std=a_noise,
        additional_gyro_noise_std=g_noise,additional_bias=bias.tolist(),
        additional_accel_bias_walk=.002,additional_gyro_bias_walk=.0003)


def valid_scene(scene):
    # Mixed-catalog stable IDs: ProcTHOR 0..191, HSSD 200..320 are training pools.
    return (0<=scene<192 and scene!=1) or 200<=scene<=320


def check_splits(training,validation):
    if not training or not validation or set(training)&set(validation):
        raise ValueError('Nonempty, disjoint training/validation scenes are required')
    if any(not valid_scene(s) for s in training+validation):
        raise ValueError('Public ProcTHOR scene 1 and held-out scene ranges are excluded')
    if len(set(training))!=len(training) or len(set(validation))!=len(validation):
        raise ValueError('Duplicate scenes')


def coverage_stats(ep):
    truth=ep.ground_truth_state();velocity=truth[:,7:10];speed=np.linalg.norm(velocity,axis=1)
    moving=speed>.05
    return dict(speed_mean_m_s=float(speed.mean()),speed_p95_m_s=float(np.quantile(speed,.95)),
        angular_speed_p95_rad_s=float(np.quantile(np.linalg.norm(truth[:,10:13],axis=1),.95)),
        lateral_fraction_mean=float(np.mean(np.abs(velocity[moving,0])/speed[moving])) if moving.any() else 0.,
        forward_fraction_mean=float(np.mean(np.abs(velocity[moving,2])/speed[moving])) if moving.any() else 0.,
        displacement_m=float(np.linalg.norm(np.diff(truth[:,:3],axis=0),axis=1).sum()))


def collect_scene(args):
    import lite_profile
    # Parent prepares sources before launching workers; do not rewrite shared C++ here.
    collectors={}
    for profile in ['lite','full']:
        common.configure_profile(profile)
        folder=args.out/'generation_jobs'/f'worker_{os.getpid()}'/profile;folder.mkdir(parents=True,exist_ok=True)
        collectors[profile]=common.TraceCollector(folder,prepare_sources=False)
    from hyperlux.datasets.procthor import Train200
    from hyperlux.datasets.hssd import Train125
    if args.scene<200:
        reference=Train200().references[args.scene];name=f'ProcTHOR-Train-{args.scene}';catalog='procthor'
    else:
        reference=Train125().references[args.scene-200];name=f'HSSD-Train-{args.scene-200}';catalog='hssd'
    spec=importlib.util.spec_from_file_location('coverage_scene_assets',HERE.parent/'1_generative_ssm/scene_assets.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    folder=args.out/'traces'/args.split;folder.mkdir(parents=True,exist_ok=True)
    windows={p:[] for p in collectors};groups={p:[] for p in collectors};metadata=[]
    with tempfile.TemporaryDirectory(prefix='coverage-scene-',dir=args.out) as scratch:
        scene_path,removed=helper.prepare_scene(reference,scratch)
        for condition_index,condition in enumerate(CONDITIONS):
            seed=args.seed+(1_000_000_000 if args.split=='validation' else 0)+args.scene*1_000_000+condition_index*10_000
            sim=CoverageSim(instances=args.instances,duration_seconds=args.duration,
                fov=condition['fov'],fov_range=condition['fov_range'],waypoints=48,
                hold_seconds=1.,motion=condition['motion'],spool=str(args.out/'spool'))
            simulation=simulate
            if args.collector=='ssm':
                from ssm_collection import episodes_ssm
                simulation=episodes_ssm
            generator=simulation(sim,{name:scene_path},episodes=args.episodes_per_scene,seed=seed,
                camera=photometric_camera(condition['photometric']),name=f'coverage_{args.split}_{condition_index}')
            episode_count=0
            try:
                for index,ep in enumerate(generator):
                    ep,corruption=perturb_imu(ep,condition['imu'],seed+index+700_000)
                    group=condition_index*args.episodes_per_scene+index
                    sizes={}
                    for profile,collector in collectors.items():
                        _,w=collector.collect(ep);windows[profile].append(w)
                        groups[profile].append(np.full(len(w),group,np.int32));sizes[profile]=len(w)
                    metadata.append(dict(condition=condition,seed=seed,group=group,source=ep.meta,
                        imu_corruption=corruption,coverage=coverage_stats(ep),windows=sizes))
                    print(f'{args.split} {name} {condition["name"]} episode {index}: {sizes}',flush=True)
                    episode_count+=1;del ep
            finally:generator.close()
            if episode_count!=args.episodes_per_scene:raise RuntimeError('Incomplete scene condition')
    path=folder/f'round_0000_scene_{args.scene:03d}.npz'
    temporary=path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,scene=args.scene,
            window_full=np.concatenate(windows['full']),window_lite=np.concatenate(windows['lite']),
            groups_full=np.concatenate(groups['full']),groups_lite=np.concatenate(groups['lite']))
    temporary.replace(path)
    common.atomic_json(path.with_suffix('.json'),dict(scene_id=args.scene,split=args.split,catalog=catalog,
        sha256=sha(path),episodes=metadata,removed_empty_primitives=removed,
        profiles=['lite','full'],collection_backend=args.collector,trace_schema='diverse_targets_v1'))


def load_windows(directory,profile,scene_ids,limit,seed):
    rng=np.random.default_rng(seed);values=None;priorities=None;count=0
    for scene in scene_ids:
        path=directory/f'round_0000_scene_{scene:03d}.npz'
        meta=json.loads(path.with_suffix('.json').read_text())
        if meta['trace_schema']!='diverse_targets_v1' or sha(path)!=meta['sha256']:
            raise ValueError(f'Invalid trace shard {path}')
        with np.load(path) as d:
            rows=d['window_'+profile]
        if not len(rows):continue
        rows=np.column_stack([np.full(len(rows),scene),rows]);p=rng.random(len(rows));count+=len(rows)
        values=rows if values is None else np.concatenate([values,rows])
        priorities=p if priorities is None else np.concatenate([priorities,p])
        if len(values)>limit:
            keep=np.argpartition(priorities,limit-1)[:limit];values=values[keep];priorities=priorities[keep]
    if values is None:raise ValueError(f'No usable {profile} windows')
    return values,count


def task_data(name,values):
    scene=values[:,0].astype(int);w=values[:,1:];direction=w[:,8:11];distance=w[:,11];truth=w[:,18:21]
    along=(direction*truth).sum(1);length=np.linalg.norm(truth,axis=1)
    perpendicular=np.linalg.norm(truth-direction*along[:,None],axis=1)
    if name=='measurement_confidence':
        angle=np.arctan2(perpendicular,np.maximum(along,1e-6))
        y=np.column_stack([(angle/np.maximum(w[:,14],.02))**2,
                          ((along-distance)/np.maximum(w[:,15],.01))**2]).clip(0,100)
        return w[:,:8],y,scene,'variance'
    valid=(along>.005)&(distance>.005)&(length>.01)&(along/np.maximum(length,1e-9)>.7)
    return w[valid,:8],np.log(along[valid]/distance[valid]).clip(-np.log(2),np.log(2))[:,None],scene[valid],'regression'


def scale_distance_metrics(checkpoint,values):
    from train import MLP
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=MLP(8,1);model.load_state_dict(saved['state_dict']);model.eval()
    w=values[:,1:];truth=w[:,18:21];direction=w[:,8:11]
    along=(truth*direction).sum(1);length=np.linalg.norm(truth,axis=1);distance=w[:,11]
    valid=(along>.005)&(distance>.005)&(length>.01)&(along/np.maximum(length,1e-9)>.7)
    features=(w[valid,:8]-saved['mean'])/saved['std']
    with torch.no_grad():log_scale=model(torch.tensor(features,dtype=torch.float32)).numpy()[:,0]
    error=distance[valid]*np.exp(np.clip(log_scale,-np.log(2),np.log(2)))-along[valid]
    return dict(windows=int(valid.sum()),projected_displacement_rmse_m=float(np.sqrt(np.mean(error**2))),
                projected_displacement_mae_m=float(np.mean(np.abs(error))))


def completed_training_scenes(args):
    return [scene for scene in args.train_scenes if all((args.out/'traces/train'/
        f'round_0000_scene_{scene:03d}{suffix}').exists() for suffix in ['.npz','.json'])]


def streaming_chunk(args,scenes,validation):
    import lite_profile
    summary={}
    for target in args.targets:
        profile,name=TARGETS[target];root=HERE/'lite' if profile=='lite' else HERE
        initial=args.out/'initial_models'/profile/name;candidate=args.out/'models'/profile/name
        if not initial.exists():shutil.copytree(root/'models'/name,initial)
        if not candidate.exists():shutil.copytree(initial,candidate)
        tr,_=load_windows(args.out/'traces/train',profile,scenes,args.max_windows,args.seed)
        x,y,scene_ids,task=task_data(name,np.concatenate([tr,validation[profile]]))
        fitting=lite_profile.fit_lite if profile=='lite' else fit
        result=fitting(name,x,y,scene_ids,task,args.stream_epochs,args.seed,
            validation_scenes=args.validation_scenes,patience=args.stream_epochs+1,
            min_delta=args.min_delta,learning_rate=args.learning_rate,
            model_root=args.out/'models'/profile,warm_start=True)
        result.update(training_strategy='streaming_warmup',complete_dataset=False,
                      available_scenes=scenes,early_stopping_enabled=False)
        common.atomic_json(candidate/'training.json',result)
        summary[target]={k:result[k] for k in ['epochs','initial_validation_loss','validation_loss']}
    return summary


def collect_while_training(args):
    """Fixed validation first; isolated GPU producer and CPU training consumer.

    This follows the producer/consumer pattern in 1_generative_ssm/streaming.py.
    Checkpoint warm starts retain weights; optimizer state restarts per chunk.
    """
    import copy
    validation_args=copy.copy(args);validation_args.train_scenes=[]
    common.generate_parallel(validation_args)
    validation={profile:load_windows(args.out/'traces/validation',profile,args.validation_scenes,
        args.max_windows,args.seed)[0] for profile in {TARGETS[t][0] for t in args.targets}}
    # A generation-only invocation owns the existing bounded scene scheduler.
    log_path=args.out/'stream_generation.log';log=log_path.open('a')
    command=[sys.executable,'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--generation-only']
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    active={'producer':(process,log,log_path,time.monotonic())}
    progress_path=args.out/'stream_state.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else dict(chunks=[])
    previous=None
    try:
        while True:
            available=completed_training_scenes(args)
            code=process.poll()
            if len(available)>=args.stream_min_scenes and tuple(available)!=previous and code is None:
                print(f'Streaming CPU training: {len(available)}/{len(args.train_scenes)} scenes ready; GPU collection continues.',flush=True)
                summary=streaming_chunk(args,available,validation)
                previous=tuple(available)
                progress['chunks'].append(dict(scenes=available.copy(),models=summary))
                common.atomic_json(progress_path,progress)
            if code is not None:
                if code:raise RuntimeError(f'GPU producer failed (exit {code}); see {log_path}. Checkpoints and completed shards are preserved.')
                break
            time.sleep(1)
    finally:common._stop_collectors(active)
    print('Collection finished. Starting final fixed-dataset fits with early stopping enabled.',flush=True)


def parse():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--collector',choices=['benchmark','ssm'],default='ssm')
    p.add_argument('--reuse-from',type=Path,help='Import completed, verified shards from the previous diverse run')
    p.add_argument('--train-scenes',nargs='+',type=int,default=list(range(18,42))+list(range(200,208)))
    p.add_argument('--validation-scenes',nargs='+',type=int,default=[180,181,182,183,312,313,314,315])
    p.add_argument('--episodes-per-scene',type=int,default=2,help='Flights per scene PER condition (three conditions)')
    p.add_argument('--duration',type=float,default=60.)
    p.add_argument('--instances',type=int,default=2)
    p.add_argument('--generation-workers',type=int,default=2)
    p.add_argument('--jit-cache',type=Path,help='Writable HyperLux build cache; default under --out/cache/hyperlux')
    p.add_argument('--epochs',type=int,default=1500)
    p.add_argument('--epoch-patience',type=int,default=60)
    p.add_argument('--learning-rate',type=float,default=.0005)
    p.add_argument('--min-delta',type=float,default=1e-4)
    p.add_argument('--max-windows',type=int,default=100_000)
    p.add_argument('--seed',type=int,default=2162026)
    p.add_argument('--targets',nargs='+',choices=list(TARGETS),default=list(TARGETS))
    p.add_argument('--stream',action=argparse.BooleanOptionalAction,default=True,help='Overlap CPU training with GPU collection after validation is fixed')
    p.add_argument('--stream-epochs',type=int,default=25)
    p.add_argument('--stream-min-scenes',type=int,default=2)
    p.add_argument('--generation-only',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--reuse-traces',action='store_true')
    p.add_argument('--publish',action='store_true',help='Replace only the two targeted active models after training')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--worker-task',type=Path,help=argparse.SUPPRESS)
    return p


def main():
    parser=parse();args=parser.parse_args()
    if args.worker_task:
        args=argparse.Namespace(**json.loads(args.worker_task.read_text()));args.out=Path(args.out)
        args.collector=getattr(args,'collector','benchmark')
        torch.set_num_threads(1);cv2.setNumThreads(1);collect_scene(args);return
    args.out=(args.out or Path(tempfile.gettempdir())/f'viobench-{os.getuid()}'/('diverse_targets_ssm' if args.collector=='ssm' else 'diverse_targets')).resolve();check_splits(args.train_scenes,args.validation_scenes)
    if len(set(args.targets))!=len(args.targets):parser.error('Duplicate targets')
    for name in ['episodes_per_scene','instances','generation_workers','epochs','epoch_patience','max_windows','stream_epochs','stream_min_scenes']:
        if getattr(args,name)<1:parser.error(name+' must be positive')
    if min(args.duration,args.learning_rate,args.min_delta)<=0:parser.error('Duration/LR/min-delta must be positive')
    config=dict(train_scenes=args.train_scenes,validation_scenes=args.validation_scenes,
        duration=args.duration,episodes_per_scene=args.episodes_per_scene,instances=args.instances,
        seed=args.seed,collector=args.collector,conditions=CONDITIONS,motions=MOTIONS,max_windows=args.max_windows,source_sha256=sha(Path(__file__)),
        full_base_sha256=sha(HERE/'base/solution.cpp'),lite_base_sha256=sha(HERE/'lite/base/solution.cpp'))
    # JSON canonicalization makes tuple motion values comparable after resuming.
    config=json.loads(json.dumps(config))
    if args.plan:print(json.dumps(dict(dataset=config,training=vars(args)),indent=2,default=str));return
    args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    old=args.out/'config.json'
    if old.exists():
        prior=json.loads(old.read_text());current=config.copy()
        # Training/scheduling edits do not change the generation recipe.
        prior.pop('source_sha256',None);current.pop('source_sha256',None)
        if prior!=current:raise ValueError('Dataset configuration changed; use another --out')
    common.atomic_json(old,config)
    # Configure writable caches before the simulator or asset catalog is loaded.
    previous=os.environ.get('CONTA_CACHE',str(Path.home()/'.cache/conta'))
    os.environ['CONTA_CACHE']=str(args.out/'cache/conta')
    os.environ['CONTA_SEARCH_PATHS']=os.pathsep.join(dict.fromkeys([previous,str(Path.home()/'.cache/conta'),
        *filter(None,os.environ.get('CONTA_SEARCH_PATHS','').split(os.pathsep))]))
    os.environ['VIOBENCH_CACHE']=str(args.out/'cache/viobench')
    os.environ['HYPERLUX_CACHE_DIR']=str((args.jit_cache or args.out/'cache/hyperlux').resolve())
    import lite_profile
    common.FULL_GENERATE();lite_profile.generate()
    expected=[args.out/'traces'/split/f'round_0000_scene_{s:03d}.npz' for split,scenes in
              [('train',args.train_scenes),('validation',args.validation_scenes)] for s in scenes]
    if args.reuse_from:
        previous=json.loads((args.reuse_from/'config.json').read_text())
        for key in ['train_scenes','validation_scenes','duration','episodes_per_scene','instances','seed','conditions','motions','full_base_sha256','lite_base_sha256']:
            if previous.get(key)!=config.get(key):raise ValueError(f'Cannot reuse: {key} differs')
        for destination in expected:
            source=args.reuse_from/'traces'/destination.parent.name/destination.name
            if destination.exists() or not source.exists() or not source.with_suffix('.json').exists():continue
            meta=json.loads(source.with_suffix('.json').read_text())
            if sha(source)!=meta['sha256']:raise ValueError(f'Invalid reused shard {source}')
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination);shutil.copyfile(source.with_suffix('.json'),destination.with_suffix('.json'))
            print(f'Reused completed scene {destination.name}',flush=True)
    missing=[p for p in expected if not p.exists() or not p.with_suffix('.json').exists()]
    if missing:
        if args.reuse_traces:raise ValueError(f'Missing cached shard: {missing[0]}')
        args.worker_entry=str(Path(__file__).resolve())
        if args.stream and not args.generation_only:
            collect_while_training(args)
        else:common.generate_parallel(args)
    if args.generation_only:return
    state_path=args.out/'state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(models={})
    criterion=dict(patience=args.epoch_patience,min_delta=args.min_delta,learning_rate=args.learning_rate)
    same_criterion=state.get('criterion')==criterion
    for target in args.targets:
        profile,name=TARGETS[target];profile_root=HERE/'lite' if profile=='lite' else HERE
        candidate=args.out/'models'/profile/name;initial=args.out/'initial_models'/profile/name
        if not initial.exists():shutil.copytree(profile_root/'models'/name,initial)
        if not candidate.exists():shutil.copytree(initial,candidate)
        previous_result=state['models'].get(target)
        if previous_result and previous_result['stop_reason']=='validation_plateau' and same_criterion:
            print(f'{target}: already plateaued; keeping its best checkpoint.',flush=True);continue
        tr,total_train=load_windows(args.out/'traces/train',profile,args.train_scenes,args.max_windows,args.seed)
        va,total_val=load_windows(args.out/'traces/validation',profile,args.validation_scenes,args.max_windows,args.seed)
        x,y,scene,task=task_data(name,np.concatenate([tr,va]))
        fitting=lite_profile.fit_lite if profile=='lite' else fit
        meta=fitting(name,x,y,scene,task,args.epochs,args.seed,validation_scenes=args.validation_scenes,
            patience=args.epoch_patience,min_delta=args.min_delta,learning_rate=args.learning_rate,
            model_root=args.out/'models'/profile,warm_start=True)
        meta.update(profile=profile,public_episodes_used=False,base_sha256=sha(profile_root/'base/solution.cpp'),
            training_strategy='diverse_fixed_dataset',generation=config,
            training_data_sha256=hashlib.sha256(''.join(json.loads(p.with_suffix('.json').read_text())['sha256'] for p in expected).encode()).hexdigest(),
            data=[json.loads(p.with_suffix('.json').read_text()) for p in expected],
            available_training_windows=total_train,available_validation_windows=total_val)
        if profile=='full':
            meta['validation_distance_metrics']=dict(
                incumbent=scale_distance_metrics(initial/'checkpoint.pt',va),
                candidate=scale_distance_metrics(candidate/'checkpoint.pt',va))
        common.atomic_json(candidate/'training.json',meta)
        state['models'][target]={k:meta[k] for k in ['epochs','best_epoch','stop_reason','initial_validation_loss',
            'validation_loss','train_samples','validation_samples']}
        common.atomic_json(state_path,state)
    if args.publish:
        for target in args.targets:
            profile,name=TARGETS[target];root=HERE/'lite' if profile=='lite' else HERE
            for filename in ['weights.h','checkpoint.pt','training.json']:
                destination=root/'models'/name/filename;temporary=destination.with_suffix(destination.suffix+'.tmp')
                shutil.copyfile(args.out/'models'/profile/name/filename,temporary);temporary.replace(destination)
    state['criterion']=criterion
    state['stop_reason']='validation_plateau' if all(state['models'][t]['stop_reason']=='validation_plateau' for t in args.targets) else 'max_epochs'
    common.atomic_json(state_path,state)
    print(json.dumps(state,indent=2));print(f'Candidates and original backups: {args.out}')
    print('Evaluate unaligned error as well as Sim(3) ATE; component loss does not guarantee trajectory improvement.')

if __name__=='__main__':main()
