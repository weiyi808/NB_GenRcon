import copy
import tempfile
import unittest
from pathlib import Path

from nb_code.texture_reliability.protocol_v2 import audit_protocol, freeze_protocol, audit_references


def document():
    return {'schema_version':2,'scenes':[{'id':'new/a','family':'corner','split':'test',
        'used_for_design':False,'conditioning':['photo-a'],'heldout':['photo-b'],
        'prior_views':['photo-a'],'geometry_protocol':'provided_geometry'}]}


class ProtocolTests(unittest.TestCase):
    def test_prior_and_view_leakage(self):
        value = document()
        self.assertTrue(audit_protocol(value)['strict_texture_holdout'])
        value['scenes'][0]['prior_views'] = ['photo-a','photo-b']
        self.assertFalse(audit_protocol(value)['strict_texture_holdout'])
        value['scenes'][0]['conditioning'].append('photo-b')
        with self.assertRaisesRegex(ValueError,'overlap'):
            audit_protocol(value)

    def test_family_and_development_cannot_be_new_test(self):
        value = document()
        second = copy.deepcopy(value['scenes'][0])
        second.update(id='new/b',split='train')
        value['scenes'].append(second)
        with self.assertRaisesRegex(ValueError,'family'):
            audit_protocol(value)
        value = document()
        value['scenes'][0]['used_for_design'] = True
        with self.assertRaisesRegex(ValueError,'development'):
            audit_protocol(value)

    def test_unknown_provenance_is_diagnostic_not_strict(self):
        value = document()
        value['scenes'][0]['prior_views'] = None
        self.assertFalse(audit_protocol(value)['strict_texture_holdout'])

    def test_image_alias_cannot_cross_scene_splits(self):
        value = document()
        other = copy.deepcopy(value['scenes'][0])
        other.update(id='other/scene',family='other-family',split='train')
        value['scenes'].append(other)
        with self.assertRaisesRegex(ValueError,'image'):
            audit_protocol(value)

    def test_development_image_alias_cannot_be_reintroduced_as_test(self):
        value = document()
        old = copy.deepcopy(value['scenes'][0])
        old.update(id='old/scene',family='old-family',split='development',used_for_design=True)
        value['scenes'].insert(0,old)
        with self.assertRaisesRegex(ValueError,'image'):
            audit_protocol(value)

    def test_freeze_is_immutable_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'protocol.json'
            digest = freeze_protocol(path,document())
            self.assertEqual(digest,freeze_protocol(path,document()))
            value = document()
            value['scenes'][0]['family'] = 'different'
            with self.assertRaisesRegex(ValueError,'frozen'):
                freeze_protocol(path,value)

    def test_difficult_reference_is_counted_not_deleted(self):
        result = audit_references([{'id':'clear','cer':0.,'characters':10},
                                   {'id':'hard','cer':.35,'characters':20}],.2)
        self.assertEqual(result['total_regions'],2)
        self.assertEqual(result['difficult_ids'],['hard'])
        self.assertEqual(result['total_characters'],30)


if __name__ == '__main__':
    unittest.main()
