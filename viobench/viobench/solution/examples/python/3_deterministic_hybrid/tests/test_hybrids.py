"""Checks export parity and the absence of baseline estimator changes."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from prepare import NAMES, generate
from train import MLP, Tracker


class ExportTests(unittest.TestCase):
    def test_cpp_matches_pytorch(self):
        rng=np.random.default_rng(116)
        with tempfile.TemporaryDirectory() as scratch:
            for mode,name in enumerate(NAMES,1):
                with self.subTest(model=name):
                    folder=HERE/'models'/name
                    checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
                    model=Tracker() if mode==2 else MLP(6 if mode==1 else 8,2 if mode==3 else 3 if mode==4 else 1)
                    model.load_state_dict(checkpoint['state_dict']);model.eval()
                    source=Path(scratch)/'probe.cpp';library=Path(scratch)/'probe.so'
                    source.write_text(f'#define HYBRID_MODE {mode}\n#include "{folder}/weights.h"\n#include "{HERE}/common/network.h"\n'
                                      'extern "C" void infer(const float* x,float* y){'+('neural_track' if mode==2 else 'neural_mlp')+'(x,y);}\n')
                    subprocess.run(['g++','-shared','-fPIC','-O2',str(source),'-o',str(library)],check=True)
                    # A unique path avoids dlopen reusing a prior model's library.
                    unique=Path(scratch)/(name+'.so');library.rename(unique)
                    lib=ct.CDLL(str(unique));lib.infer.argtypes=[ct.c_void_p,ct.c_void_p]
                    dim=128 if mode==2 else (6 if mode==1 else 8)
                    for _ in range(10):
                        x=rng.normal(size=dim).astype(np.float32)
                        if mode==2:tx=x
                        else:tx=(x-checkpoint['mean'])/checkpoint['std']
                        with torch.no_grad():expected=model(torch.tensor(tx[None,:])).numpy()[0]
                        got=np.empty_like(expected);lib.infer(x.ctypes.data,got.ctypes.data)
                        np.testing.assert_allclose(got,expected,rtol=2e-5,atol=2e-5)

    def test_training_excludes_public_and_heldout(self):
        for name in NAMES:
            with self.subTest(model=name):
                meta=json.loads((HERE/'models'/name/'training.json').read_text())
                self.assertFalse(meta['public_episodes_used'])
                self.assertNotIn(meta['validation_scene'],meta['training_scenes'])
                self.assertTrue(all(2<=row['scene_id']<192 for row in meta['data']))

    def test_baseline_snapshot_and_generated_hooks(self):
        self.assertEqual((HERE/'base/solution.cpp').read_bytes(),(HERE.parent/'2_deterministic/solution.cpp').read_bytes())
        before=(HERE/'common/estimator.inc').read_bytes();generate()
        self.assertEqual(before,(HERE/'common/estimator.inc').read_bytes())
        for mode,name in enumerate(NAMES,1):
            text=(HERE/'models'/name/'solution.cpp').read_text()
            self.assertIn(f'#define HYBRID_MODE {mode}\n',text)

if __name__=='__main__':unittest.main()
