import unittest
import os
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from types import SimpleNamespace
from trimesh.visual.material import PBRMaterial

from nb_code.render_strings_glb import camera_clip, base_color_pixels


class StringsRenderTests(unittest.TestCase):
    def test_native_photo_source_names_distinguish_prior_and_original(self):
        from nb_code.render_strings_glb import is_native_photo_part
        self.assertTrue(is_native_photo_part('chunk_007_camera026'))
        self.assertTrue(is_native_photo_part('chunk_007_camera026_rgb_0_-2_3'))
        for name in ['chunk_007', 'chunk_007_prior', 'chunk_007_camera026_prior', 'front']:
            self.assertFalse(is_native_photo_part(name))

    def test_clip_matches_opencv_pixels_for_non_square_image(self):
        vertices = np.array([[0, 0, 2], [.4, -.2, 3], [-.1, .3, 1]])
        pose = np.eye(4)[:3]
        pose[:, 3] = [.1, -.05, .5]
        k = np.array([[900, 0, 730], [0, 880, 490], [0, 0, 1]])
        clip = camera_clip(vertices, pose, k, 1507, 1001)
        ndc = clip[:, :3] / clip[:, 3:]
        pixels = np.c_[(ndc[:, 0]+1)*1507/2, (1-ndc[:, 1])*1001/2]
        xyz = vertices + pose[:, 3]
        expected = (xyz @ k.T)[:, :2] / xyz[:, 2:]
        np.testing.assert_allclose(pixels, expected, atol=1e-4)

    def test_near_and_far_map_to_clip_depth_endpoints(self):
        v = np.array([[0, 0, .01], [0, 0, 1000]])
        clip = camera_clip(v, np.eye(4)[:3], np.eye(3), 100, 100)
        np.testing.assert_allclose(clip[:, 2]/clip[:, 3], [-1, 1], atol=1e-6)

    def test_untextured_base_color_is_not_multiplied_twice(self):
        image = Image.new('RGB', (1, 1), (128, 64, 32))
        part = SimpleNamespace(base_color=image,
                               material=PBRMaterial(baseColorFactor=[128, 64, 32, 255]))
        np.testing.assert_allclose(base_color_pixels(part)[0, 0], [128/255, 64/255, 32/255])

    @unittest.skipUnless(os.environ.get('GENRECON_RUN_CUDA_TESTS') == '1', 'explicit CUDA integration test')
    def test_full_scene_gpu_render_occludes_rear_material(self):
        import trimesh
        from nb_code.render_strings_glb import main

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            scene = trimesh.Scene()
            quad = np.array([[-.8, -.4, 2], [.8, -.4, 2], [.8, .4, 2], [-.8, .4, 2]])
            for name, scale, color in [('chunk_000_camera000', 1., 'red'), ('chunk_000_prior', 1.5, 'green')]:
                world = quad * scale
                glb = np.c_[world[:, 0], world[:, 2], -world[:, 1]]
                texture = Image.new('RGB',(16,16),color)
                if color=='red':
                    texture.paste('blue',(0,0,4,4))
                    texture.paste('green',(10,12,16,16))
                visual = trimesh.visual.texture.TextureVisuals(
                    uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
                    material=PBRMaterial(baseColorTexture=texture))
                scene.add_geometry(trimesh.Trimesh(glb, [[0, 1, 2], [0, 2, 3]],
                                                  visual=visual, process=False), geom_name=name)
            scene.export(root/'scene.glb')
            photo = root/'test.png'
            Image.new('RGB', (64, 32), 'white').save(photo)
            camera = dict(name='test.png', image_path=str(photo), width=64, height=32,
                          intrinsics=[[32, 0, 32], [0, 32, 16], [0, 0, 1]],
                          world_to_camera=np.eye(4)[:3].tolist())
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(train=['unused.png'], test_cameras=[camera])))
            args = ['render', '--glb', str(root/'scene.glb'), '--manifest', str(manifest),
                    '--output', str(root/'render'), '--max-side', '64']
            with patch.object(sys, 'argv', args):
                self.assertEqual(main(), 0)
            import hashlib
            report = json.loads((root/'render/report.json').read_text())
            for name in ('test_reference.png', 'test_render.png', 'test_visible.png'):
                self.assertEqual(report['artifact_sha256'][name],
                                 hashlib.sha256((root/'render'/name).read_bytes()).hexdigest())
            self.assertEqual(report['records'][0]['photo_projected_visible_fraction'], 1.)
            with Image.open(root/'render/test_photo_support.png') as image:
                self.assertEqual(np.asarray(image)[16, 32], 255)
            with Image.open(root/'render/test_render.png') as image:
                self.assertEqual(image.size, (64, 32))
                pixel = np.array(image)[16, 32]
                self.assertGreater(pixel[0], 250)
                self.assertLess(pixel[1], 5)
            from nb_code.prepare_local_texture import prepare
            (root/'cameras.json').write_text(json.dumps(dict(scene=[dict(
                img_path=str(photo), extrinsics_c0=np.eye(4).tolist(),
                intrinsics=(np.diag([1/64, 1/32, 1.])@np.asarray(camera['intrinsics'])).tolist())], chunks=[])))
            (root/'chunk_transforms.json').write_text(json.dumps(dict(chunks=[
                dict(index=0, M_original_to_chunk=np.eye(4).tolist())])))
            local_manifest = root/'conditioning_manifest.json'
            prepare(root, local_manifest)
            local_args = [*args, '--conditioning-views']
            local_args[local_args.index('--manifest')+1] = str(local_manifest)
            local_args[local_args.index('--output')+1] = str(root/'conditioning')
            local_args += ['--raster-face-batch','1']
            with patch.object(sys, 'argv', local_args):
                self.assertEqual(main(), 0)
            conditioned = json.loads((root/'conditioning/report.json').read_text())
            self.assertEqual(conditioned['view_role'], 'conditioning')
            self.assertIn('not held-out', conditioned['scope'])
            for suffix in ['render','visible','photo_support']:
                with Image.open(root/f'render/test_{suffix}.png') as a,Image.open(root/f'conditioning/test_{suffix}.png') as b:
                    np.testing.assert_array_equal(np.asarray(a),np.asarray(b))


if __name__ == '__main__':
    unittest.main()
