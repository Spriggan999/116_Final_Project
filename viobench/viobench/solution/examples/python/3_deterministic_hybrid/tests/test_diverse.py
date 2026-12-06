"""Coverage generation, corruption, split, and target-isolation regression checks."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train_diverse as diverse


class CoverageTests(unittest.TestCase):
    def test_disjoint_scene_catalogs_exclude_public_and_heldout(self):
        diverse.check_splits([18,200],[180,312])
        for train,val in [([1],[180]),([192],[180]),([321],[180]),([200],[200])]:
            with self.assertRaises(ValueError):diverse.check_splits(train,val)

    def test_motion_headers_use_distinct_physical_parameters(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'VIOBENCH_CACHE':folder}):
            paths=[]
            for name,params in diverse.MOTIONS.items():
                path=diverse.CoverageSim(motion=name).render_header(200.)
                text=path.read_text();paths.append(path)
                self.assertIn(f'CRUISE_SPEED_MIN = {params[0]}',text)
                self.assertIn(f'MAX_YAW_RATE = {params[3]}',text)
            self.assertEqual(len(set(paths)),3)

    def test_photometric_augmentation_is_deterministic_and_rgb_uint8(self):
        image=np.full((1,8,8,3),.5,np.float32)
        for style in ['clean','dim','bright']:
            factories=[diverse.photometric_camera(style)(np.random.default_rng(1),200) for _ in range(2)]
            outputs=[f[1](image,np.random.default_rng(2)) for f in factories]
            np.testing.assert_array_equal(outputs[0],outputs[1])
            self.assertEqual(outputs[0].dtype,np.uint8);self.assertEqual(outputs[0].shape,(8,8,3))
        clean=diverse.photometric_camera('clean')(np.random.default_rng(1),200)[1](image,np.random.default_rng(2))
        self.assertTrue((clean==128).all())

    def test_imu_corruption_preserves_timestamps_truth_and_original(self):
        from dataclasses import dataclass
        @dataclass
        class Episode:
            imu:object
            truth:object
        imu=np.column_stack([np.arange(100)*.005,np.zeros((100,6))])
        original=Episode(imu.copy(),object())
        a,meta=diverse.perturb_imu(original,'strong',116)
        b,_=diverse.perturb_imu(original,'strong',116)
        np.testing.assert_array_equal(a.imu,b.imu)
        np.testing.assert_array_equal(a.imu[:,0],imu[:,0])
        np.testing.assert_array_equal(original.imu,imu)
        self.assertIs(a.truth,original.truth)
        self.assertGreater(np.linalg.norm(a.imu[:,1:]),0)

    def test_target_selection_preserves_profile_labels_and_bounds(self):
        rows=np.zeros((4,22));rows[:,0]=[18,18,180,180]
        w=rows[:,1:];w[:,8]=1;w[:,11]=.1;w[:,14:16]=.03;w[:,18]=.15
        x,y,scene,task=diverse.task_data('translation_scale',rows)
        self.assertEqual(task,'regression');self.assertEqual(x.shape,(4,8))
        np.testing.assert_allclose(y,np.log(1.5))
        _,y,_,task=diverse.task_data('measurement_confidence',rows)
        self.assertEqual(task,'variance');self.assertEqual(y.shape,(4,2))
        self.assertEqual(diverse.TARGETS['lite_confidence'],('lite','measurement_confidence'))
        self.assertEqual(diverse.TARGETS['normal_scale'],('full','translation_scale'))

if __name__=='__main__':unittest.main()

class StreamingTests(unittest.TestCase):
    def test_only_atomic_completed_shards_become_training_data(self):
        import argparse
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'traces/train';p.mkdir(parents=True)
            (p/'round_0000_scene_018.npz').touch()
            args=argparse.Namespace(out=root,train_scenes=[18,19])
            self.assertEqual(diverse.completed_training_scenes(args),[])
            (p/'round_0000_scene_018.json').write_text('{}')
            self.assertEqual(diverse.completed_training_scenes(args),[18])

    def test_warmup_disables_early_stopping_and_uses_both_scene_sets(self):
        import argparse
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            args=argparse.Namespace(out=Path(folder),targets=['normal_scale'],max_windows=100,seed=116,
                validation_scenes=[180],stream_epochs=5,min_delta=.0001,learning_rate=.001)
            train=np.zeros((3,22));train[:,0]=18
            val=np.zeros((2,22));val[:,0]=180
            for rows in [train,val]:
                w=rows[:,1:];w[:,8]=1;w[:,11]=.1;w[:,18]=.15
            result=dict(epochs=5,initial_validation_loss=1.,validation_loss=.5)
            with patch.object(diverse,'load_windows',return_value=(train,3)),patch.object(diverse,'fit',return_value=result) as fitting:
                diverse.streaming_chunk(args,[18],{'full':val})
            kwargs=fitting.call_args.kwargs
            self.assertGreater(kwargs['patience'],args.stream_epochs)
            np.testing.assert_array_equal(fitting.call_args.args[3],[18,18,18,180,180])
            self.assertFalse((args.out/'models/full/translation_scale/training.json').read_text().find('"early_stopping_enabled": false')<0)
