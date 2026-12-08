import json
from pathlib import Path
import tempfile
import unittest

from nb_code.run_joint_texture_v2 import experiment_protocol


class PublicTextureProtocolTests(unittest.TestCase):
    def document(self):
        return {'schema_version': 2, 'producer_inputs': {'mesh': 'mesh', 'transforms': 'pose', 'cameras': 'camera', 'images': {'0':'train'}},
                'scenes': [{'id': 'strings360/books', 'family': 'strings360/books',
                            'split': 'development', 'used_for_design': True,
                            'conditioning': ['train'], 'heldout': ['test'],
                            'prior_views': ['train'], 'geometry_protocol': 'provided_geometry'}]}

    def test_explicit_protocol_is_bound_to_actual_sources(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'protocol.json'
            doc = self.document()
            path.write_text(json.dumps(doc))
            inputs = dict(doc['producer_inputs'], images={'0': 'train'})
            self.assertEqual(experiment_protocol(path, Path('books'), inputs), doc)
            with self.assertRaises(ValueError):
                experiment_protocol(path, Path('books'), dict(inputs, mesh='changed'))
            with self.assertRaises(ValueError):
                experiment_protocol(path, Path('books'), dict(inputs, images={'0': 'test'}))

    def test_default_is_not_mislabeled_as_private_scene(self):
        inputs = {'images': {'0': 'train'}}
        doc = experiment_protocol(None, Path('new_public_scene'), inputs)
        self.assertEqual(doc['scenes'][0]['id'], 'provided/new_public_scene')
        self.assertEqual(doc['scenes'][0]['split'], 'development')
        self.assertIsNone(doc['scenes'][0]['prior_views'])

    def test_swapped_allowed_photos_do_not_pass_camera_binding(self):
        with tempfile.TemporaryDirectory() as d:
            doc = self.document()
            doc['scenes'][0]['conditioning'] = ['a','b']
            doc['scenes'][0]['prior_views'] = ['a','b']
            doc['producer_inputs']['images'] = {'0':'a','1':'b'}
            path = Path(d)/'protocol.json'
            path.write_text(json.dumps(doc))
            actual = dict(doc['producer_inputs'], images={'0':'b','1':'a'})
            with self.assertRaises(ValueError):
                experiment_protocol(path, Path('books'), actual)


if __name__ == '__main__':
    unittest.main()
