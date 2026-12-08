import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image

from nb_code.compare_strings_previews import compare_previews


class StringsComparisonTests(unittest.TestCase):
    def test_three_panels_require_same_reference_and_record_masks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dirs = [root/'baseline',root/'method']
            for path in dirs:
                path.mkdir()
                (path/'report.json').write_text(json.dumps({'manifest_sha256':'same',
                    'records':[{'name':'frame.jpg','test_index':0,'size':[8,4]}]}))
                Image.new('RGB',(8,4),'white').save(path/'frame_reference.png')
                Image.new('RGB',(8,4),'red').save(path/'frame_render.png')
                Image.new('L',(8,4),255).save(path/'frame_visible.png')
            report = compare_previews(*dirs,root/'comparison')
            self.assertTrue(report['records'][0]['geometry_mask_equal'])
            with Image.open(root/'comparison/frame_reference_original_method.png') as image:
                self.assertEqual(image.size,(24,32))
            labelled = compare_previews(*dirs, root/'labelled',
                                        baseline_label='current texture v1', method_label='track guard v2')
            self.assertEqual(labelled['panel_labels'],
                             ['held-out reference', 'current texture v1', 'track guard v2'])
            for path in dirs:
                report_path = path/'report.json'
                report = json.loads(report_path.read_text())
                report['view_role'] = 'conditioning'
                report_path.write_text(json.dumps(report))
            local = compare_previews(*dirs, root/'conditioning')
            self.assertEqual(local['panel_labels'][0], 'conditioning input (not held out)')
            with self.assertRaisesRegex(ValueError, 'relabeled'):
                compare_previews(*dirs, root/'invalid_label', reference_label='held-out reference')
            Image.new('RGB',(8,4),'black').save(dirs[1]/'frame_reference.png')
            with self.assertRaises(ValueError):
                compare_previews(*dirs,root/'invalid')

    def test_mask_shape_cannot_broadcast(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name,height in [('baseline',4),('method',1)]:
                path = root/name
                path.mkdir()
                (path/'report.json').write_text(json.dumps({'manifest_sha256':'same',
                    'records':[{'name':'frame.jpg','test_index':0,'size':[8,4]}]}))
                for suffix in ('reference','render'):
                    Image.new('RGB',(8,4),'white').save(path/f'frame_{suffix}.png')
                Image.new('L',(8,height),255).save(path/'frame_visible.png')
            with self.assertRaises(ValueError):
                compare_previews(root/'baseline',root/'method',root/'invalid')


if __name__ == '__main__':
    unittest.main()
