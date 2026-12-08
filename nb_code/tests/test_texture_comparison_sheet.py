import unittest
from PIL import Image

from nb_code.compare_texture_evidence import create_sheet, comparison_inputs
from pathlib import Path


class ComparisonSheetTests(unittest.TestCase):
    def test_named_candidate_comparison_and_legacy_layout_are_explicit(self):
        directories,labels = comparison_inputs(Path('/before'),candidates=['observable background=/after'])
        self.assertEqual(directories,[Path('/before'),Path('/after')])
        self.assertEqual(labels,['frozen current','observable background'])
        self.assertEqual(len(comparison_inputs(Path('/a'),Path('/b'),Path('/c'))[0]),3)

    def test_comparison_cannot_mix_named_and_legacy_candidates(self):
        with self.assertRaises(ValueError):
            comparison_inputs(Path('/a'),Path('/b'),Path('/c'),['new=/d'])

    def test_matching_frames_have_fixed_panel_sizes(self):
        result = create_sheet([Image.new('RGB',(20,10),'red'),Image.new('RGB',(20,10),'blue')],['before','after'])
        self.assertEqual(result.size,(40,38))
        self.assertEqual(result.getpixel((2,30)),(255,0,0))
        self.assertEqual(result.getpixel((22,30)),(0,0,255))

    def test_different_frame_sizes_are_not_silently_rescaled(self):
        with self.assertRaises(ValueError):
            create_sheet([Image.new('RGB',(20,10)),Image.new('RGB',(10,10))],['a','b'])
