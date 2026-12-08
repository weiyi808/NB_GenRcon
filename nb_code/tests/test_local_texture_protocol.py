import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nb_code.texture_reliability.view_protocol import evaluation_cameras
from nb_code.prepare_local_texture import local_camera_record, prepare, verify_local_manifest


class LocalTextureProtocolTests(unittest.TestCase):
    def test_frozen_local_sources_and_photos_are_enforced(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            photo = root/'input.png'
            Image.new('RGB', (16, 16), 'white').save(photo)
            (root/'scene.glb').write_bytes(b'geometry identity fixture')
            camera = dict(img_path=str(photo), intrinsics=np.eye(3).tolist(),
                          extrinsics_c0=np.eye(4).tolist())
            calibration = root/'cameras.json'
            calibration.write_text(json.dumps(dict(scene=[camera], chunks=[])))
            (root/'chunk_transforms.json').write_text(json.dumps(dict(chunks=[
                dict(index=0, M_original_to_chunk=np.eye(4).tolist())])))
            path = root/'manifest.json'
            prepare(root, path)
            manifest = json.loads(path.read_text())
            verify_local_manifest(manifest)
            original = photo.read_bytes()
            Image.new('RGB', (16, 16), 'black').save(photo)
            with self.assertRaisesRegex(ValueError, 'photo changed'):
                verify_local_manifest(manifest)
            photo.write_bytes(original)
            calibration.write_text(calibration.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                verify_local_manifest(manifest)

    def test_conditioning_requires_explicit_mode_and_training_membership(self):
        camera = {'name':'input.jpg'}
        manifest = dict(train=['input.jpg'], input_cameras=[camera], test_cameras=[])
        with self.assertRaises(ValueError):
            evaluation_cameras(manifest)
        self.assertEqual(evaluation_cameras(manifest, conditioning=True), [camera])
        with self.assertRaises(ValueError):
            evaluation_cameras({**manifest, 'train':[]}, conditioning=True)
        with self.assertRaises(ValueError):
            evaluation_cameras({**manifest, 'input_cameras':[camera, camera]}, conditioning=True)

    def test_default_heldout_rejects_training_leakage(self):
        camera = {'name':'input.jpg'}
        with self.assertRaises(ValueError):
            evaluation_cameras(dict(train=['input.jpg'], test_cameras=[camera]))
        self.assertEqual(evaluation_cameras(dict(train=['train.jpg'], test_cameras=[camera])), [camera])

    def test_local_record_uses_original_world_pose_and_full_image_intrinsics(self):
        from types import SimpleNamespace
        w = np.eye(4)
        w[:3, :3] *= 2
        w[:3, 3] = [1, 2, 3]
        c = SimpleNamespace(image_path=Path('/tmp/input.jpg'), index=4, width=120, height=80,
                            intrinsics_norm=np.array([[.5, 0, .4], [0, .6, .7], [0, 0, 1.]]),
                            extrinsics_c0=np.linalg.inv(w))
        row = local_camera_record(c, w)
        self.assertEqual(row['name'], 'input.jpg')
        np.testing.assert_allclose(row['world_to_camera'], np.eye(4))
        np.testing.assert_allclose(row['intrinsics'], [[60, 0, 48], [0, 48, 56], [0, 0, 1]])


if __name__ == '__main__':
    unittest.main()
