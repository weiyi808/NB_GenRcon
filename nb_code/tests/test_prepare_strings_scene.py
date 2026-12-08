import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import pycolmap

from nb_code.prepare_strings_scene import prepare_scene, split_views


class PrepareStringsSceneTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'
        model = source / 'sparse' / '0'
        model.mkdir(parents=True)
        (source / 'images').mkdir()
        (model / 'cameras.txt').write_text('1 PINHOLE 4 3 4 4 2 1.5\n')
        records = []
        for i in range(9):
            name = f'{i:05d}.png'
            color = (255, 0, 0) if i % 8 == 0 else (0, 0, 255)
            Image.new('RGB', (4, 3), color).save(source / 'images' / name)
            records.extend([f'{i+1} 1 0 0 0 0 0 0 1 {name}', '1 1 99'])
        (model / 'images.txt').write_text('\n'.join(records) + '\n')
        track = ' '.join(f'{i+1} 0' for i in range(9))
        (model / 'points3D.txt').write_text(f'99 0 0 3 255 0 0 0.1 {track}\n')
        return source

    def test_split_is_sorted_and_has_official_stride(self):
        train, test = split_views(['c.jpg', 'a.jpg', 'b.jpg'], 2)
        self.assertEqual(train, ['b.jpg'])
        self.assertEqual(test, ['a.jpg', 'c.jpg'])
        with self.assertRaises(ValueError):
            split_views(['a', 'a'])
        with self.assertRaises(ValueError):
            split_views(['a', 'b'], 1)

    def test_export_filters_tracks_recolors_and_roundtrips_poses(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            output = root / 'prepared'
            manifest = prepare_scene(source, output)
            self.assertEqual(len(manifest['train']), 7)
            self.assertEqual(len(manifest['test']), 2)
            self.assertFalse((output / 'rgb' / '00000.png').exists())
            exported = pycolmap.Reconstruction(output / 'colmap')
            self.assertEqual(len(exported.images), 7)
            self.assertEqual(len(exported.points3D), 1)
            point = exported.points3D[99]
            np.testing.assert_array_equal(point.color, [0, 0, 255])
            self.assertEqual(len(point.track.elements), 7)
            for image in exported.images.values():
                np.testing.assert_allclose(image.cam_from_world().matrix(), np.eye(4)[:3])
                self.assertNotIn(image.name, manifest['test'])
            disk = json.loads((output / 'split_manifest.json').read_text())
            self.assertEqual(disk['point_color_source'], 'training_observations_only')
            self.assertIn('full-view', disk['sfm_protocol'])
            self.assertEqual(len(disk['test_cameras']), 2)
            with self.assertRaises(FileExistsError):
                prepare_scene(source, output)

    def test_missing_training_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            (source / 'images' / '00001.png').unlink()
            with self.assertRaises(FileNotFoundError):
                prepare_scene(source, root / 'prepared')

    def test_bad_dimensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            Image.new('RGB', (8, 6)).save(source / 'images' / '00001.png')
            with self.assertRaises(ValueError):
                prepare_scene(source, root / 'prepared')

    def test_outside_observation_is_removed_not_clamped(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            path = source / 'sparse' / '0' / 'images.txt'
            lines = path.read_text().splitlines()
            lines[3] = '-0.3 1 99'
            path.write_text('\n'.join(lines) + '\n')
            result = prepare_scene(source, root / 'prepared')
            exported = pycolmap.Reconstruction(root / 'prepared' / 'colmap')
            self.assertEqual(result['excluded_training_observations'], 1)
            self.assertEqual(len(exported.points3D[99].track.elements), 6)
            self.assertFalse(exported.images[2].points2D[0].has_point3D())

    def test_test_image_rgb_is_never_read(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            for name in ['00000.png', '00008.png']:
                (source / 'images' / name).write_bytes(b'not an image')
            self.assertEqual(len(prepare_scene(source, root / 'prepared')['train']), 7)

    def test_up_alignment_preserves_projection_and_transforms_test_cameras(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = self.fixture(root)
            result = prepare_scene(source, root / 'prepared', align_camera_up=True)
            matrix = np.array(result['world_from_source'])
            rotation = matrix[:3, :3]
            np.testing.assert_allclose(rotation @ [0, -1, 0], [0, 0, 1], atol=1e-12)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation), 1)
            exported = pycolmap.Reconstruction(root / 'prepared' / 'colmap')
            point = exported.points3D[99].xyz
            for image in exported.images.values():
                projected = image.cam_from_world().matrix() @ np.r_[point, 1]
                np.testing.assert_allclose(projected, [0, 0, 3], atol=1e-12)
            test_pose = np.array(result['test_cameras'][0]['world_to_camera'])
            np.testing.assert_allclose(test_pose @ np.r_[point, 1], [0, 0, 3], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
