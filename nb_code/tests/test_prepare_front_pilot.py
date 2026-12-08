from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from nb_code.prepare_front_pilot import backproject_depth, cv_pose, prepare
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.front_pilot_contract import verify_prepared_input


class PrepareFrontPilotTests(unittest.TestCase):
    def test_blender_depth_and_pose_roundtrip(self):
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        intrinsics = np.array([[1., 0, 1], [0, 1, 1], [0, 0, 1]])
        points = backproject_depth(np.full((2, 2), 2.), np.array([0]), intrinsics, pose)
        np.testing.assert_allclose(points, [[0, 3, 1]])
        camera = points @ cv_pose(pose)[:3, :3].T + cv_pose(pose)[:3, 3]
        np.testing.assert_allclose(camera, [[-1, -1, 2]])

    def test_prepare_never_reads_heldout_depth_or_rgb(self):
        import OpenEXR
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source'
            render = source/'render'
            render.mkdir(parents=True)
            locations = []
            for i in range(11):
                pose = np.eye(4)
                pose[0, 3] = i*.1
                locations.append(dict(index=f'{i:04d}', transform_matrix=pose.tolist(), frames=[]))
                if i < 8:
                    Image.new('RGB', (4, 4), 'red').save(render/f'render_{i:04d}.webp')
                    OpenEXR.File({}, {'Z':np.full((4, 4), 2., np.float32)}).write(str(render/f'depth_{i:04d}.exr'))
            (render/'meta.json').write_text(json.dumps(dict(camera_angle_x=.7, locations=locations)))
            (source/'manifest.json').write_text(json.dumps(dict(room_id='house/room', archives={'render':{'files':{
                path.name:{'sha256':hash_file(path)} for path in render.iterdir()}}})))
            audit = root/'audit.json'
            audit.write_text(json.dumps(dict(source_manifest_sha256=hash_file(source/'manifest.json'),
                metadata_sha256=hash_file(render/'meta.json'), hypotheses={'listed_furniture/index':{'summary':{
                    'matched_views':11, 'mean_mask_iou':1., 'camera_z_mean_view_median_error':0.}}})))
            output = root/'prepared'
            prepare(SimpleNamespace(source=source, audit=audit, output=output, point_count=10, seed=42))
            split = json.loads((output/'split_manifest.json').read_text())
            self.assertEqual(len(split['train']), 8)
            self.assertEqual(len(split['test_cameras']), 3)
            self.assertEqual(len(list((output/'rgb').glob('*.png'))), 8)
            self.assertEqual(len((output/'colmap/points3D.txt').read_text().splitlines()), 10)
            self.assertFalse(split['paper_reproduction'])
            (render/'depth_0000.exr').write_bytes(b'changed after correspondence audit')
            with self.assertRaisesRegex(ValueError, 'Frozen raw asset'):
                prepare(SimpleNamespace(source=source, audit=audit, output=root/'bad', point_count=10, seed=42))
            self.assertFalse((root/'bad').exists())
            (output/'colmap/points3D.txt').write_text('changed prior\n')
            with self.assertRaises(ValueError):
                verify_prepared_input(output)
