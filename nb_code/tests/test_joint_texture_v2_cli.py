import os
import subprocess
import sys
import unittest
import numpy as np
from pathlib import Path

from nb_code.run_joint_texture_v2 import _sample, calibration_identity
from types import SimpleNamespace


class CliTests(unittest.TestCase):
    def test_shell_help_does_not_require_cuda(self):
        script = Path(__file__).resolve().parents[2]/'07_区域完整性联合纹理实验.sh'
        result = subprocess.run(['bash',str(script),'--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('cell-size',result.stdout)

    def test_calibration_identity_is_portable_but_detects_changed_pose(self):
        a = SimpleNamespace(index=0,image_path='/local/photo.jpg',intrinsics_norm=np.eye(3),extrinsics_c0=np.eye(4))
        b = SimpleNamespace(index=0,image_path='/remote/photo.jpg',intrinsics_norm=np.eye(3),extrinsics_c0=np.eye(4))
        self.assertEqual(calibration_identity([a]),calibration_identity([b]))
        b.extrinsics_c0[0,3] = 1
        self.assertNotEqual(calibration_identity([a]),calibration_identity([b]))
    def test_sampling_batches_more_than_opencv_dimension_limit(self):
        image = np.full((8,8,3),123,np.uint8)
        result = _sample(image,np.full((40000,2),3.5))
        self.assertEqual(result.shape,(40000,3))
        self.assertTrue((result==123).all())

    def test_help_is_cpu_only_and_describes_development_scope(self):
        result = subprocess.run([sys.executable,'-m','nb_code.run_joint_texture_v2','--help'],
            capture_output=True,text=True,env=os.environ.copy())
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--detections',result.stdout)
        self.assertIn('development',result.stdout)


if __name__ == '__main__':
    unittest.main()
