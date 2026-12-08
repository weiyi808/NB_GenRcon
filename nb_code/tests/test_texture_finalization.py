import unittest
import json
import tempfile
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
from argparse import Namespace
from pathlib import Path

from nb_code.finalize_texture_scene import stage_commands, verify_sources, main
from nb_code.texture_reliability.protocol_v2 import hash_file


class FinalizationTests(unittest.TestCase):
    def test_controller_feedback_updates_preview_and_final_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = root/'chunk_007'/'selection'
            selection.mkdir(parents=True)
            (selection/'report.json').write_text('{}')
            called = []
            def process(command,**kwargs):
                called.append(command)
                if command[3]=='nb_code.export_photo_materials':
                    output = Path(command[command.index('--output')+1])
                    output.mkdir()
                    glb = output/'chunk_007_photo_native.glb'
                    glb.write_bytes(b'result')
                    feedback = 'feedback' in output.name
                    (output/'report.json').write_text(json.dumps({'glb_sha256':hash_file(glb),'projected_faces':1,
                        'complete_predicted_text_regions':1,'rejected_atomic_sources':[] if feedback else [{'atom':1,'label':1}]}))
                return SimpleNamespace(returncode=0)
            argv = ['finalize','--scene-dir',str(root),'--root',str(root),'--parts','chunk_007','--comparison-root',str(root)]
            with patch('sys.argv',argv),patch('nb_code.finalize_texture_scene.verify_sources'),patch('nb_code.finalize_texture_scene.subprocess.run',side_effect=process),contextlib.redirect_stdout(io.StringIO()):
                main()
            report = json.loads((root/'finalization_photo_v4.json').read_text())
            self.assertEqual(report['status'],'complete')
            self.assertFalse(report['promoted'])
            self.assertEqual(report['outputs']['chunk_007']['feedback_rounds'],1)
            preview = called[-1]
            self.assertIn('photo_v4_feedback1',preview[preview.index('--glb')+1])

    def test_preflight_rejects_changed_scene_even_when_outputs_exist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = root/'chunk_007'/'selection'
            selection.mkdir(parents=True)
            base = root/'base'
            base.mkdir()
            (root/'scene.glb').write_bytes(b'changed geometry')
            (root/'chunk_transforms.json').write_bytes(b'transform')
            (selection/'state.npz').write_bytes(b'selection fixture')
            (selection/'report.json').write_text(json.dumps({'base':str(base),'artifacts':{'state.npz':hash_file(selection/'state.npz')}}))
            (base/'report.json').write_text(json.dumps({'inputs':{'mesh':'old mesh','transforms':'old transform'}}))
            with self.assertRaisesRegex(ValueError,'geometry/transform differs'):
                verify_sources(root,root,['chunk_007'])

    def args(self,**changes):
        return Namespace(**{**dict(parts=['chunk_007'],scene_dir=Path('/scene'),root=Path('/run'),
            global_name='g',support_name='s',photo_name='p',preview_name='v',integrity_cost=.02,
            max_color_error=6.,max_pixel_error=.25,skip_preview=False,comparison_root=Path('/best'),
            cameras=[11,26,44]),**changes})

    def test_stages_are_ordered_and_pass_original_selection(self):
        stages = stage_commands(self.args())
        self.assertEqual([s[1] for s in stages],['reconcile','complete','export','preview'])
        self.assertIn('/run/chunk_007/selection',stages[1][2])
        self.assertIn('/run/chunk_007/p/chunk_007_photo_native.glb',stages[3][2])

    def test_rejects_unsafe_or_duplicate_names(self):
        for changes in ({'parts':['../chunk_007']},{'parts':['chunk_007','chunk_007']},
                        {'photo_name':'selection'},{'support_name':'g'}):
            with self.assertRaises(ValueError):
                stage_commands(self.args(**changes))

    def test_headless_without_reference_is_explicit(self):
        with self.assertRaises(ValueError):
            stage_commands(self.args(comparison_root=None))
        self.assertEqual(len(stage_commands(self.args(skip_preview=True,comparison_root=None))),3)
