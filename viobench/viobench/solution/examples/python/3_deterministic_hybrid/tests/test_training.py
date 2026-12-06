"""Regression checks for warm starts, scene isolation and streaming objectives."""
import json
import hashlib
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from train import MLP, export, fit
from train_fresh import check_scenes, load_split, make_tasks, TraceCollector


class TrainingTests(unittest.TestCase):
    def test_warm_start_never_discards_better_incumbent(self):
        rng=np.random.default_rng(116)
        model=MLP(8,1)
        with torch.no_grad():
            for param in model.parameters():param.zero_()
        x=rng.normal(2,3,size=(100,8)).astype(np.float32)
        y=np.zeros((100,1),np.float32);scene=np.repeat([10,11],50)
        with tempfile.TemporaryDirectory() as folder:
            export('translation_scale',model,np.zeros(8,np.float32),np.ones(8,np.float32),{},folder)
            result=fit('translation_scale',x,y,scene,'regression',10,116,
                       validation_scenes=[11],patience=3,model_root=folder)
            self.assertEqual(result['best_epoch'],0)
            self.assertEqual(result['validation_loss'],0)
            self.assertEqual(result['stop_reason'],'validation_plateau')

    def test_warm_start_renormalization_preserves_predictions(self):
        rng=np.random.default_rng(6);torch.manual_seed(6)
        model=MLP(8,1);old_mean=np.ones(8,np.float32);old_std=np.full(8,2,np.float32)
        x=rng.normal(3,4,size=(100,8)).astype(np.float32)
        with torch.no_grad():y=model(torch.tensor((x-old_mean)/old_std)).numpy()
        scene=np.repeat([10,11],50)
        with tempfile.TemporaryDirectory() as folder:
            export('translation_scale',model,old_mean,old_std,{},folder)
            result=fit('translation_scale',x,y.clip(-np.log(2),np.log(2)),scene,'regression',1,116,
                       validation_scenes=[11],model_root=folder)
            self.assertLess(result['initial_validation_loss'],1e-10)
            self.assertLessEqual(result['validation_loss'],result['initial_validation_loss'])

    def test_scene_leakage_rejected(self):
        for train,val in [([1],[180]),([192],[180]),([10],[10]),([],[180])]:
            with self.subTest(train=train,val=val):
                with self.assertRaises(ValueError):check_scenes(train,val)
        check_scenes([0,2,10],[180,181])

    def test_controller_transitions_never_cross_episodes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            # Three windows in episode 0 and two in episode 1: exactly 3 transitions.
            window=np.zeros((5,21));window[:,:8]=np.arange(5)[:,None]
            np.savez(path/'round_0000_scene_010.npz',scene=10,patch=np.zeros((8,138)),
                     window=window,window_group=np.array([0,0,0,1,1]))
            pools,counts=load_split(path,100,100,116)
            self.assertEqual(counts['control'],3)
            np.testing.assert_array_equal(pools['control'][:,1],np.array([0,1,3]))
            pools,counts=load_split(path,3,2,116)
            self.assertEqual(len(pools['patch']),3)
            self.assertEqual(len(pools['window']),2)
            self.assertEqual(counts['window'],5)

    def test_fixed_dataset_reuses_cache_and_skips_completed_models(self):
        import train_fresh as fresh
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for split,scene in [('train',10),('validation',180)]:
                directory=root/'traces'/split;directory.mkdir(parents=True)
                windows=np.zeros((4,21));windows[:,8]=1;windows[:,11]=.05
                windows[:,14:16]=.03;windows[:,18]=.05
                patches=np.zeros((8,138));patches[:,6]=1
                path=directory/f'round_0000_scene_{scene:03d}.npz'
                np.savez(path,scene=scene,patch=patches,window=windows,window_group=np.zeros(4,int))
                path.with_suffix('.json').write_text(json.dumps(dict(split=split,scene_id=scene,
                    round=0,sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
                # An old extra round must not become part of the fixed dataset.
                np.savez(directory/f'round_0001_scene_{scene:03d}.npz',scene=scene,
                         patch=patches,window=windows,window_group=np.zeros(4,int))
            argv=['train_fresh.py','--out',str(root),'--train-scenes','10',
                  '--validation-scenes','180','--reuse-traces','--no-publish']
            result=dict(epochs=10,best_epoch=5,stop_reason='validation_plateau',
                        initial_validation_loss=1.,validation_loss=.5,train_samples=8,validation_samples=8)
            with patch.object(sys,'argv',argv),patch.object(fresh,'fit',return_value=result.copy()) as fitting, \
                 patch.object(fresh,'TraceCollector',side_effect=AssertionError('GPU unexpectedly invoked')), \
                 patch.object(fresh,'generate_split',side_effect=AssertionError('Regeneration unexpectedly invoked')):
                fresh.main()
                self.assertEqual(fitting.call_count,5)
                state=json.loads((root/'fixed_state.json').read_text())
                self.assertEqual(state['stop_reason'],'validation_plateau')
                self.assertEqual(state['train_trace_counts']['patch'],8)
                fresh.main()
                self.assertEqual(fitting.call_count,5)

    def test_parallel_generation_is_bounded_and_reuses_completed_scenes(self):
        import train_fresh as fresh
        import argparse
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cached=root/'traces/validation';cached.mkdir(parents=True)
            (cached/'round_0000_scene_180.npz').touch()
            (cached/'round_0000_scene_180.json').write_text('{}')
            args=argparse.Namespace(out=root,train_scenes=[10,11,12,13],validation_scenes=[180],
                                    generation_workers=2,worker_task=None)
            processes=[];peak=[]
            class FakeProcess:
                def __init__(self,*a,**kwargs):
                    self.polls=0;self.done=False;self.pid=12345+len(processes)
                    self.command=a[0];self.options=kwargs
                    processes.append(self)
                    peak.append(sum(not p.done for p in processes))
                def poll(self):
                    self.polls+=1
                    if self.polls==1:return None
                    self.done=True;return 0
                def wait(self):self.done=True;return 0
            with patch.object(fresh.subprocess,'Popen',FakeProcess),patch.object(fresh.time,'sleep'):
                fresh.generate_parallel(args)
            self.assertEqual(len(processes),4)
            self.assertEqual(max(peak),2)
            for process in processes:
                self.assertTrue(process.options['start_new_session'])
                self.assertIn('--worker-task',process.command)
            timing=json.loads((root/'generation_timing.json').read_text())
            self.assertEqual(len(timing['completed']),4)

    def test_real_collector_accepts_episode_and_emits_finite_traces(self):
        from viobench.tools.datasets.episode import Episode
        from viobench.tools.abi.config import make_config, transform, R_BODY_CAMERA_FORWARD
        rng=np.random.default_rng(116)
        import cv2
        texture=rng.integers(0,256,size=(480,640,3),dtype=np.uint8)
        times=np.arange(50)*.05
        frames=np.stack([cv2.warpAffine(texture,np.array([[1.,0.,float(i)],[0.,1.,0.]]),(640,480),
                                       borderMode=cv2.BORDER_REFLECT) for i in range(len(times))])
        it=np.arange(-.05,2.5,.005)
        imu=np.column_stack([it,np.zeros(len(it)),np.zeros(len(it)),np.full(len(it),9.81),np.zeros((len(it),3))])
        gt=np.column_stack([it,np.zeros((len(it),3)),np.zeros((len(it),3)),np.ones(len(it))])
        mount=transform(R_BODY_CAMERA_FORWARD,[0,0,0])
        ep=Episode('synthetic-test',make_config(channels=3,num_frames=len(times),T_body_camera=mount),
                   times,frames,imu,gt,mount)
        with tempfile.TemporaryDirectory() as folder:
            collector=TraceCollector(Path(folder));patches,windows=collector.collect(ep)
            self.assertGreater(len(patches),0)
            self.assertEqual(patches.shape[1],138);self.assertEqual(windows.shape[1],21)
            self.assertTrue(np.isfinite(patches).all());self.assertTrue(np.isfinite(windows).all())

if __name__=='__main__':unittest.main()
