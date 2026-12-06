"""Updated source locations, unchanged-weight provenance and baseline parity."""
import ctypes as ct
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from baseline_compatibility import model_provenance, digest
from prepare import NAMES


class AdaptationTests(unittest.TestCase):
    def test_preserved_training_hashes_and_current_inference_hashes(self):
        for profile, filename in [('full','solution.cpp'), ('lite','solution_lite.cpp')]:
            root = HERE if profile == 'full' else HERE/'lite'
            canonical = HERE.parent/'2_deterministic'/filename
            self.assertEqual((root/'base/solution.cpp').read_bytes(), canonical.read_bytes())
            for name in NAMES:
                with self.subTest(profile=profile, model=name):
                    trained = json.loads((root/'models'/name/'training.json').read_text())
                    info = model_provenance(root, name, canonical)
                    self.assertEqual(info['base_sha256'], trained['base_sha256'])
                    self.assertEqual(info['inference_base_sha256'], digest(canonical))
                    self.assertFalse(info['baseline_adaptation']['retrained'])
            generated = (root/'common/estimator.inc').read_text()
            self.assertIn('if (RANK_FAST)', generated)
            self.assertIn('if (SUB_CAP > 0 && want > SUB_CAP)', generated)

    def test_changed_weights_reject_compatibility(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'base').mkdir()
            shutil.copyfile(HERE/'base/previous_solution.cpp', root/'base/previous_solution.cpp')
            shutil.copyfile(HERE/'baseline_compatibility.json', root/'baseline_compatibility.json')
            shutil.copytree(HERE/'models/translation_scale', root/'models/translation_scale')
            with (root/'models/translation_scale/weights.h').open('a') as stream:
                stream.write('\n// changed\n')
            with self.assertRaisesRegex(RuntimeError, 'Stale'):
                model_provenance(root, 'translation_scale', HERE/'base/solution.cpp')

    def test_collectors_match_current_baselines_without_neural_hooks(self):
        from viobench.tools.abi.config import default_guest_config
        abi = HERE.parents[2]/'runtime/native'
        config = json.dumps(default_guest_config()).encode()
        for profile, filename in [('full','solution.cpp'), ('lite','solution_lite.cpp')]:
            root = HERE if profile == 'full' else HERE/'lite'
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as folder:
                libraries = []
                for name, source in [('baseline', HERE.parent/'2_deterministic'/filename),
                                     ('collector', root/'common/collect.cpp')]:
                    target = Path(folder)/(name+'.so')
                    subprocess.run(['g++','-shared','-fPIC','-O2','-I'+str(abi),str(source),'-o',str(target)], check=True)
                    lib = ct.CDLL(str(target))
                    lib.init.argtypes = [ct.c_char_p,ct.c_uint32]
                    lib.step.argtypes = [ct.c_double,ct.c_void_p,ct.c_void_p,ct.c_int32,ct.c_void_p]
                    self.assertEqual(lib.init(config,len(config)),0)
                    libraries.append(lib)
                texture = np.random.default_rng(116).integers(0,256,(240,320,3),dtype=np.uint8)
                for index in range(100):
                    frame = np.ascontiguousarray(np.roll(texture,max(0,index-12)//4,axis=1))
                    times = index*.05-np.arange(9,-1,-1)*.005
                    imu = np.zeros((10,7),np.float64)
                    imu[:,0] = times
                    imu[:,3] = 9.81
                    imu[:,4] = .002 if index>12 else 0
                    imu = np.ascontiguousarray(imu)
                    outputs = []
                    for lib in libraries:
                        output = np.zeros(13,np.float64)
                        self.assertEqual(lib.step(index*.05,frame.ctypes.data,imu.ctypes.data,10,output.ctypes.data),0)
                        outputs.append(output)
                    np.testing.assert_allclose(outputs[0],outputs[1],atol=1e-12,rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
