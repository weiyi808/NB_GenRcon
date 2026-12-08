import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nb_code.prepare_strings_scene import prepare_scene
from nb_code.prepare_strings_texture_inputs import prepare_texture_inputs
from nb_code.tests import test_prepare_strings_scene as scene_tests
from nb_code.texture_projection.cameras import load_camera_bundle, project_world_points
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


class StringsTextureInputTests(unittest.TestCase):
    def test_raw_intrinsics_match_raw_rgb_and_chunk_similarity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = scene_tests.PrepareStringsSceneTests().fixture(root)
            train = root/'train'
            prepare_scene(source, train)
            baseline = root/'baseline'
            (baseline/'glb_preview').mkdir(parents=True)
            (baseline/'glb_preview/scene.glb').write_bytes(b'provided GLB')
            (baseline/'clean_points.ply').write_bytes(b'provided points')
            (baseline/'args.json').write_text(json.dumps({'path':str(train)}))
            matrix = np.diag([.5, .5, .5, 1.])
            matrix[:3, 3] = [1, -2, 3]
            (baseline/'chunk_transforms.json').write_text(json.dumps(
                {'chunks': [{'index': 0, 'M_original_to_chunk': matrix.tolist()}]}))
            entry = {'image_sha256': hash_file(train/'rgb/00001.png'),
                     'detections': [{'quad_norm': [[0,0],[1,0],[1,1],[0,1]],
                                     'confidence': .9, 'kind': 'input_text_detector'}]}
            detections = root/'detections.json'
            config = {'max_side':1600}
            detections.write_text(json.dumps({'schema_version': 2, 'transcripts_stored': False,
                'config':config, 'cameras':{'42':entry},
                'fingerprint':fingerprint({'images':{'42':entry['image_sha256']},'config':config})}))
            output = root/'texture'
            prepare_texture_inputs(baseline, train, output, detections)
            bundle = load_camera_bundle(output/'cameras.json', output/'chunk_transforms.json')
            self.assertEqual(len(bundle.cameras), 7)
            camera = bundle.cameras[0]
            uv, depth = project_world_points([[0,0,3]], camera, bundle.world_to_chunk0)
            np.testing.assert_allclose(uv, [[2,1.5]], atol=1e-12)
            np.testing.assert_allclose(depth, [3], atol=1e-12)
            np.testing.assert_allclose(np.diag([4,3,1])@camera.intrinsics_norm,
                                       [[4,0,2],[0,4,1.5],[0,0,1]], atol=1e-12)
            cache = json.loads((output/'input_detections.json').read_text())
            self.assertEqual(len(cache['cameras']), 7)
            images = {k:v['image_sha256'] for k,v in cache['cameras'].items()}
            self.assertEqual(cache['fingerprint'],fingerprint({'images':images,'config':cache['config']}))
            with self.assertRaises(FileExistsError):
                prepare_texture_inputs(baseline, train, output, detections)


if __name__ == '__main__':
    unittest.main()
