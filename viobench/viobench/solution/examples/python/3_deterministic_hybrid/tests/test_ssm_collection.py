from pathlib import Path
import sys,os,tempfile,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_diverse import CoverageSim
from ssm_collection import cadence_header,load_collector

class SSMCollectorTests(unittest.TestCase):
    def test_reuses_original_collector(self):
        self.assertEqual(load_collector().__name__,'collect_round')
        self.assertEqual(load_collector().__module__,'hybrid_ssm_collector')
    def test_camera_cadence_preserves_motion_parameters(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'VIOBENCH_CACHE':folder}):
            sim=CoverageSim(motion='fast')
            path=cadence_header(sim)
            text=path.read_text()
            self.assertIn('FRAME_STRIDE = 10;',text)
            self.assertIn('CRUISE_SPEED_MAX = 1.0;',text)
            self.assertEqual(sim.step_count(200),12000)

if __name__=='__main__':unittest.main()
