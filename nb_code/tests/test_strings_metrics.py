import math
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from nb_code.evaluate_strings_metrics import digest, evaluate, image_scores, validate_records


class StringsMetricsTests(unittest.TestCase):
    def test_identity_and_known_psnr(self):
        reference = np.zeros((16, 16, 3), dtype=np.float32)
        mask = np.ones((16, 16), dtype=bool)
        same = image_scores(reference, reference, mask)
        self.assertTrue(math.isinf(same['full_psnr']))
        self.assertAlmostEqual(same['full_ssim'], 1.)
        shifted = image_scores(reference, reference + .1, mask)
        self.assertAlmostEqual(shifted['full_psnr'], 20., places=5)
        self.assertAlmostEqual(shifted['common_visible_psnr'], 20., places=5)

    def test_mask_excludes_errors_and_empty_mask_is_not_perfect(self):
        reference = np.zeros((24, 24, 3), dtype=np.float32)
        predicted = reference.copy()
        predicted[:, :8] = 1.
        mask = np.zeros((24, 24), dtype=bool)
        mask[:, 12:] = True
        scores = image_scores(reference, predicted, mask)
        self.assertTrue(math.isinf(scores['common_visible_psnr']))
        self.assertAlmostEqual(scores['common_visible_ssim'], 1.)
        empty = image_scores(reference, predicted, np.zeros_like(mask))
        self.assertIsNone(empty['common_visible_psnr'])
        self.assertIsNone(empty['common_visible_ssim'])

    def test_rejects_broadcast_mask_and_nonfinite_pixels(self):
        image = np.zeros((16, 16, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            image_scores(image, image, np.ones((1, 16), dtype=bool))
        image[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            image_scores(image, image, np.ones((16, 16), dtype=bool))

    def test_requires_all_heldout_views_exactly_once(self):
        cameras = [{'name': 'a.jpg'}, {'name': 'b.jpg'}]
        records = [{'name': 'a.jpg', 'test_index': 0, 'size': [16, 16]},
                   {'name': 'b.jpg', 'test_index': 1, 'size': [16, 16]}]
        self.assertEqual(len(validate_records(records, cameras)), 2)
        for invalid in (records[:1], records + records[:1],
                        [records[0], dict(records[1], test_index=0)]):
            with self.assertRaises(ValueError):
                validate_records(invalid, cameras)

    def test_paired_pipeline_and_reference_integrity(self):
        import torch

        class FakeLpips(torch.nn.Module):
            def forward(self, a, b, normalize):
                self.assert_normalized = normalize
                return (a - b).square().mean()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cameras = []
            for index in range(2):
                path = root / f'input{index}.png'
                Image.new('RGB', (16, 16), (128, 128, 128)).save(path)
                cameras.append(dict(name=path.name, image_path=str(path), width=16, height=16))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(train=['train.jpg'], test_cameras=cameras)))
            options = dict(manifest=manifest, output=root / 'scores', device='cpu', max_side=16,
                           scope='MIDI public pilot; not official paper reproduction')
            for label, color in [('baseline', 100), ('method', 120)]:
                folder = root / label
                folder.mkdir()
                glb = root / f'{label}.glb'
                glb.write_bytes(b'fixture GLB identity; renderer tested separately')
                options[label], options[label + '_glb'] = folder, glb
                records = []
                for index, camera in enumerate(cameras):
                    stem = Path(camera['name']).stem
                    Image.new('RGB', (16, 16), (128, 128, 128)).save(folder / f'{stem}_reference.png')
                    Image.new('RGB', (16, 16), (color, color, color)).save(folder / f'{stem}_render.png')
                    Image.new('L', (16, 16), 255).save(folder / f'{stem}_visible.png')
                    records.append(dict(name=camera['name'], test_index=index, size=[16, 16], visible_pixels=256))
                (folder / 'report.json').write_text(json.dumps(dict(
                    manifest_sha256=digest(manifest), glb_sha256=digest(glb), records=records,
                    artifact_sha256={path.name:digest(path) for path in folder.glob('*.png')})))

            def refresh(folder, visible_count=None):
                path = folder / 'report.json'
                report = json.loads(path.read_text())
                report['artifact_sha256'] = {p.name:digest(p) for p in folder.glob('*.png')}
                if visible_count is not None:
                    report['records'][0]['visible_pixels'] = visible_count
                path.write_text(json.dumps(report))
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                result = evaluate(argparse.Namespace(**options))
            self.assertEqual(result['views'], 2)
            self.assertEqual(result['scope'], options['scope'])
            self.assertIn(options['scope'], (options['output'] / 'README.md').read_text())
            self.assertNotIn('books', (options['output'] / 'README.md').read_text())
            self.assertGreater(result['means']['current']['full_psnr'], result['means']['original']['full_psnr'])
            self.assertLess(result['means']['current']['full_lpips'], result['means']['original']['full_lpips'])
            self.assertEqual(json.loads((options['output'] / 'metrics.json').read_text())['views'], 2)
            self.assertIn('2 个留出视角', (options['output'] / 'README.md').read_text())
            options['output'] = root / 'changed_geometry'
            mask = np.zeros((16, 16), np.uint8)
            mask[:, :8] = 255
            Image.fromarray(mask).save(root / 'method/input0_visible.png')
            with patch('lpips.LPIPS', return_value=FakeLpips()), self.assertRaisesRegex(ValueError, 'artifact hash'):
                evaluate(argparse.Namespace(**options))
            refresh(root / 'method')
            with patch('lpips.LPIPS', return_value=FakeLpips()), self.assertRaisesRegex(ValueError, 'visibility count'):
                evaluate(argparse.Namespace(**options))
            refresh(root / 'method', visible_count=128)
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                changed = evaluate(argparse.Namespace(**options))
            self.assertAlmostEqual(changed['visibility']['original_visible_fraction'], 1.)
            self.assertAlmostEqual(changed['visibility']['current_visible_fraction'], .75)
            self.assertAlmostEqual(changed['visibility']['lost_visible_fraction'], .25)
            self.assertNotIn('相同几何', (options['output'] / 'README.md').read_text())
            options['output'] = root / 'perfect'
            for folder in [root / 'baseline', root / 'method']:
                for index in range(2):
                    Image.new('RGB', (16, 16), (128, 128, 128)).save(folder / f'input{index}_render.png')
                refresh(folder)
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                perfect = evaluate(argparse.Namespace(**options))
            self.assertTrue(math.isinf(perfect['means']['current']['full_psnr']))
            self.assertEqual(json.loads((options['output'] / 'metrics.json').read_text())['means']['current']['full_psnr'], 'Infinity')
            frozen_manifest = manifest.read_text()
            from nb_code.prepare_local_texture import prepare
            source = root/'local_source'
            source.mkdir()
            (source/'scene.glb').write_bytes(options['baseline_glb'].read_bytes())
            (source/'cameras.json').write_text(json.dumps(dict(scene=[
                dict(img_path=c['image_path'], intrinsics=np.eye(3).tolist(), extrinsics_c0=np.eye(4).tolist())
                for c in cameras], chunks=[])))
            (source/'chunk_transforms.json').write_text(json.dumps(dict(chunks=[
                dict(index=0, M_original_to_chunk=np.eye(4).tolist())])))
            local_manifest = root/'conditioning_manifest.json'
            prepare(source, local_manifest)
            options['manifest'] = local_manifest
            for folder in [root / 'baseline', root / 'method']:
                path = folder / 'report.json'
                report = json.loads(path.read_text())
                report.update(view_role='conditioning', manifest_sha256=digest(local_manifest))
                path.write_text(json.dumps(report))
            options.update(output=root/'conditioning', conditioning_views=True)
            with patch('lpips.LPIPS', return_value=FakeLpips()):
                conditioned = evaluate(argparse.Namespace(**options))
            self.assertEqual(conditioned['protocol']['view_role'], 'conditioning')
            self.assertIn('NOT held-out', conditioned['scope'])
            self.assertIn('2 个输入诊断视角', (options['output']/'README.md').read_text())
            self.assertNotIn('2 个留出视角', (options['output']/'README.md').read_text())
            options.update(output=root/'cannot_relabel_as_heldout', conditioning_views=False)
            with self.assertRaises(ValueError):
                evaluate(argparse.Namespace(**options))
            options['manifest'] = manifest
            manifest.write_text(frozen_manifest)
            for folder in [root / 'baseline', root / 'method']:
                path = folder / 'report.json'
                report = json.loads(path.read_text())
                report.update(view_role='heldout', manifest_sha256=digest(manifest))
                path.write_text(json.dumps(report))
            options['output'] = root / 'bad'
            Image.new('RGB', (16, 16), 'black').save(root / 'method/input0_reference.png')
            refresh(root / 'method')
            with self.assertRaisesRegex(ValueError, 'reference differs'):
                evaluate(argparse.Namespace(**options))
