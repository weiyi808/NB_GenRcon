import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import tempfile
import json

import numpy as np
from PIL import Image

from nb_code.evaluate_scannetpp_rgb import rgb_statistics, perceptual_inputs, safe_rgb_validity
from nb_code.evaluate_scannetpp_rgb import evaluate
from nb_code.scannetpp_pilot import prepare
from nb_code.texture_reliability.protocol_v2 import hash_file


class ScannetppRGBTests(unittest.TestCase):
    def test_gt_undefined_pixels_do_not_change_masked_error(self):
        reference = np.zeros((32, 32, 3), np.float32)
        prediction = reference.copy()
        prediction[:, :8] = 1.
        valid = np.ones((32, 32), bool)
        valid[:, :10] = False
        result = rgb_statistics(reference, prediction, valid)
        self.assertTrue(np.isinf(result['gt_valid_psnr']))
        self.assertAlmostEqual(result['gt_valid_window_ssim'], 1.)
        a, b = perceptual_inputs(reference, prediction, valid)
        np.testing.assert_equal(a, b)

    def test_defined_missing_geometry_is_still_penalized(self):
        reference = np.ones((16, 16, 3), np.float32)*.5
        prediction = reference+.1
        result = rgb_statistics(reference, prediction, np.ones((16, 16), bool))
        self.assertAlmostEqual(result['gt_valid_psnr'], 20., places=4)

    def test_empty_gt_is_unavailable_not_perfect_perceptual_score(self):
        image = np.zeros((16, 16, 3), np.float32)
        valid = np.zeros((16, 16), bool)
        self.assertIsNone(rgb_statistics(image, image, valid)['gt_valid_psnr'])
        self.assertEqual(perceptual_inputs(image, image, valid), (None, None))

    def test_lanczos_cannot_mix_anonymized_rgb_into_scored_pixels(self):
        valid = np.ones((64, 64), bool)
        valid[24:40, 24:40] = False
        first = np.zeros((64, 64, 3), np.uint8)
        second = first.copy()
        second[~valid] = 255
        a, b = [np.asarray(Image.fromarray(x).resize((32, 32), Image.Resampling.LANCZOS)) for x in [first, second]]
        safe = safe_rgb_validity(valid, (32, 32))
        self.assertTrue(safe.any())
        np.testing.assert_array_equal(a[safe], b[safe])

    def test_paired_contract_and_empty_gt_end_to_end(self):
        import torch

        class FakeLpips(torch.nn.Module):
            def forward(self, first, second, normalize):
                return (first-second).square().mean()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'source'
            for directory in ['dslr/nerfstudio', 'dslr/resized_undistorted_images', 'dslr/colmap', 'scans']:
                (source/directory).mkdir(parents=True)
            frames = [dict(file_path=f'{i}.JPG', transform_matrix=np.eye(4).tolist()) for i in range(9)]
            for frame in frames:
                Image.new('RGB', (16, 16), (128, 128, 128)).save(source/'dslr/resized_undistorted_images'/frame['file_path'])
            metadata = dict(w=16, h=16, fl_x=10., fl_y=10., cx=8., cy=8., frames=frames[:8], test_frames=frames[8:])
            (source/'dslr/nerfstudio/transforms_undistorted.json').write_text(json.dumps(metadata))
            (source/'dslr/train_test_lists.json').write_text(json.dumps(dict(train=[f'{i}.JPG' for i in range(8)], test=['8.JPG'], has_masks=False)))
            for name in ['cameras.txt', 'images.txt', 'points3D.txt']:
                (source/'dslr/colmap'/name).write_text('fixture')
            for name in ['mesh_aligned_0.05.ply', 'mesh_aligned_0.05_mask.txt']:
                (source/'scans'/name).write_text('identity fixture; ray geometry tested separately')
            prepared = root/'prepared'
            prepare(source, prepared)
            manifest = prepared/'split_manifest.json'
            geometry = root/'geometry'
            geometry.mkdir()
            data = geometry/'8_geometry.npz'
            np.savez_compressed(data, reference=np.ones((16, 16), np.float32))
            geo_report = dict(inputs=dict(split_sha256=hash_file(manifest),
                gt_mesh_sha256=hash_file(source/'scans/mesh_aligned_0.05.ply'),
                gt_mask_sha256=hash_file(source/'scans/mesh_aligned_0.05_mask.txt')),
                artifacts={data.name:hash_file(data)})
            (geometry/'report.json').write_text(json.dumps(geo_report))
            options = dict(input=prepared, geometry=geometry, device='cpu', output=root/'scores')
            for label, color in [('baseline', 100), ('method', 120)]:
                folder = root/label
                folder.mkdir()
                glb = root/f'{label}.glb'
                glb.write_bytes(b'GLB identity fixture')
                options[label], options[f'{label}_glb'] = folder, glb
                for suffix, mode, value in [('reference', 'RGB', 128), ('render', 'RGB', color), ('visible', 'L', 255)]:
                    Image.new(mode, (16, 16), (value,)*3 if mode == 'RGB' else value).save(folder/f'8_{suffix}.png')
                (folder/'report.json').write_text(json.dumps(dict(manifest_sha256=hash_file(manifest),
                    glb_sha256=hash_file(glb), records=[dict(name='8.JPG', test_index=0, size=[16, 16], visible_pixels=256)],
                    artifact_sha256={p.name:hash_file(p) for p in folder.glob('*.png')})))
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                evaluate(SimpleNamespace(**options))
            result = json.loads((options['output']/'metrics.json').read_text())
            self.assertGreater(result['means']['current']['gt_valid_psnr'], result['means']['original']['gt_valid_psnr'])
            np.savez_compressed(data, reference=np.zeros((16, 16), np.float32))
            options['output'] = root/'empty'
            with patch('lpips.LPIPS', return_value=FakeLpips()), self.assertRaises(ValueError):
                evaluate(SimpleNamespace(**options))
            geo_report['artifacts'][data.name] = hash_file(data)
            (geometry/'report.json').write_text(json.dumps(geo_report))
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                evaluate(SimpleNamespace(**options))
            result = json.loads((options['output']/'metrics.json').read_text())
            self.assertIsNone(result['means']['current']['gt_masked_lpips'])
            self.assertIsNone(result['means']['current']['gt_valid_psnr'])


if __name__ == '__main__':
    unittest.main()
