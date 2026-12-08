import unittest
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from nb_code.scannetpp_pilot import choose_inputs, camera_record, prepare, verify_input
from nb_code.texture_reliability.protocol_v2 import hash_file


class ScannetppPilotTests(unittest.TestCase):
    def test_training_only_deterministic_selection_excludes_bad_frames(self):
        frames = [dict(file_path=f'{i}.JPG', is_bad=i == 3) for i in range(12)]
        chosen = choose_inputs(frames, [f'{i}.JPG' for i in range(12)], ['heldout.JPG'], 8)
        self.assertEqual(len(chosen), 8)
        self.assertNotIn('3.JPG', [x['file_path'] for x in chosen])
        self.assertEqual(chosen, choose_inputs(frames, [f'{i}.JPG' for i in range(12)], ['heldout.JPG'], 8))

    def test_overlap_duplicate_or_missing_train_is_rejected(self):
        frames = [dict(file_path='a.JPG')]
        for train, test in [(['a.JPG'], ['a.JPG']), (['b.JPG'], []), (['a.JPG', 'a.JPG'], [])]:
            with self.assertRaises(ValueError):
                choose_inputs(frames, train, test, 1)

    def test_camera_is_in_aligned_mesh_world(self):
        metadata = dict(w=100, h=80, fl_x=50, fl_y=55, cx=50, cy=40)
        record = camera_record(dict(file_path='a.JPG', transform_matrix=np.eye(4).tolist()), metadata, '/source')
        expected = np.diag([1., -1., -1., 1.]) @ np.array([[0., 1, 0, 0], [1., 0, 0, 0], [0., 0, -1, 0], [0., 0, 0, 1]])
        np.testing.assert_allclose(record['world_to_camera'], expected)
        self.assertEqual(record['intrinsics'][0][0], 50)
        self.assertEqual(record['width'], 100)

    def test_invalid_camera_is_rejected(self):
        metadata = dict(w=100, h=80, fl_x=50, fl_y=55, cx=50, cy=40)
        pose = np.eye(4)
        pose[0, 0] = 2
        with self.assertRaises(ValueError):
            camera_record(dict(file_path='a.JPG', transform_matrix=pose.tolist()), metadata, '/source')

    def test_frozen_manifest_cannot_change_heldout_pose_or_drop_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source'
            dslr = source/'dslr'
            for subdir in ['nerfstudio', 'resized_undistorted_images', 'colmap']:
                (dslr/subdir).mkdir(parents=True)
            frames = [dict(file_path=f'{i}.JPG', transform_matrix=np.eye(4).tolist()) for i in range(9)]
            for frame in frames:
                Image.new('RGB', (16, 16)).save(dslr/'resized_undistorted_images'/frame['file_path'])
            metadata = dict(w=16, h=16, fl_x=10., fl_y=10., cx=8., cy=8., frames=frames[:8], test_frames=frames[8:])
            (dslr/'nerfstudio/transforms_undistorted.json').write_text(json.dumps(metadata))
            (dslr/'train_test_lists.json').write_text(json.dumps(dict(train=[f'{i}.JPG' for i in range(8)], test=['8.JPG'], has_masks=False)))
            for name in ['cameras.txt', 'images.txt', 'points3D.txt']:
                (dslr/'colmap'/name).write_text('fixture')
            output = root/'prepared'
            prepare(source, output)
            path = output/'split_manifest.json'
            original = json.loads(path.read_text())
            changed = json.loads(json.dumps(original))
            changed['test_cameras'][0]['world_to_camera'][0][3] = 2.
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                verify_input(output)
            staged_path = output/'dslr/nerfstudio/transforms_undistorted.json'
            original_staged = staged_path.read_bytes()
            staged = json.loads(staged_path.read_text())
            staged['frames'][0]['transform_matrix'][0][3] = 100.
            staged_path.write_text(json.dumps(staged))
            changed = json.loads(json.dumps(original))
            changed['artifacts']['dslr/nerfstudio/transforms_undistorted.json'] = hash_file(staged_path)
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                verify_input(output)
            staged_path.write_bytes(original_staged)
            path.write_text(json.dumps(original))
            verify_input(output)
            changed = json.loads(json.dumps(original))
            changed['artifacts'].pop(next(iter(changed['artifacts'])))
            path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                verify_input(output)


if __name__ == '__main__':
    unittest.main()
