import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nb_code.front_pilot_contract import verify_asset, verify_heldout_cameras, verify_prepared_input
from nb_code.texture_reliability.protocol_v2 import hash_file


class FrontPilotContractTests(unittest.TestCase):
    def test_raw_consumed_asset_must_match_release_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'render').mkdir()
            path = root/'render/a.exr'
            path.write_bytes(b'original')
            manifest = {'archives':{'render':{'files':{'a.exr':{'sha256':hash_file(path)}}}}}
            verify_asset(root, manifest, 'render', 'a.exr')
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_asset(root, manifest, 'render', 'a.exr')

    def test_heldout_set_and_poses_are_not_self_declared(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = dict(camera_angle_x=.7, locations=[dict(index=f'{i:04d}',
                transform_matrix=np.eye(4).tolist(), frames=[dict(type='render', width=4, height=4)]) for i in range(11)])
            focal = 2/np.tan(.35)
            split = dict(test_cameras=[dict(name=f'render_{i:04d}.webp',
                image_path=str(root/'render'/f'render_{i:04d}.webp'), width=4, height=4,
                intrinsics=[[focal, 0, 2], [0, focal, 2], [0, 0, 1]],
                world_to_camera=np.diag([1., -1., -1., 1.])[:3].tolist()) for i in [8, 9, 10]])
            verify_heldout_cameras(root, split, metadata)
            invalid = dict(test_cameras=split['test_cameras'][:1])
            with self.assertRaises(ValueError):
                verify_heldout_cameras(root, invalid, metadata)
            split['test_cameras'][0]['world_to_camera'][0][3] = .1
            with self.assertRaises(ValueError):
                verify_heldout_cameras(root, split, metadata)

    def test_missing_prepared_hashes_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'split_manifest.json').write_text(json.dumps(dict(train=['a.png'], point_count=1)))
            with self.assertRaises(ValueError):
                verify_prepared_input(root)
