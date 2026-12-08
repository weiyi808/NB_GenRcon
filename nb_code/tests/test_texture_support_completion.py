import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nb_code.complete_texture_support import main
from nb_code.texture_reliability.candidates_v2 import save_candidate_cache
from nb_code.texture_reliability.protocol_v2 import hash_file


class SupportCompletionTests(unittest.TestCase):
    def fixture(self,root):
        base,selection,original = [root/n for n in ('base','selection','original')]
        for path in (base,selection,original):
            path.mkdir()
        state = dict(face_atom=np.arange(3),camera_ids=np.array([7,8]),sample_atoms=np.repeat(np.arange(3),20),
            sample_offsets=np.arange(60),labels=np.array([2,0,2]),edges=np.array([[0,1],[1,2]]),
            is_predicted_text=np.zeros(3,bool),feasible=np.array([[1,1,1],[1,1,0],[1,1,1]],bool),
            view_quality=np.ones((2,3)))
        np.savez_compressed(base/'regions_and_decisions.npz',**state)
        base_report = {'inputs':{'fixture':'immutable'},'config':{'visibility_mode':'ray'}}
        (base/'report.json').write_text(json.dumps(base_report))
        for directory in (selection,original):
            np.savez_compressed(directory/'regions_and_decisions.npz',**state)
            report = {'base':str(base),'config':{},'artifacts':{'regions_and_decisions.npz':hash_file(directory/'regions_and_decisions.npz')}}
            (directory/'report.json').write_text(json.dumps(report))
        for camera,color in [(7,80),(8,100)]:
            valid = np.ones(60,bool)
            if camera==8:
                valid[20:40] = False
            metadata = {'scope':'development_only','source_hashes':base_report['inputs'],
                'config':base_report['config'],'camera_index':camera}
            save_candidate_cache(base/'candidates'/f'camera_{camera:03d}',metadata,
                {'valid':valid,'colors':np.full((60,3),color,np.uint8)})
        return selection,original,root/'output'

    def invoke(self,paths,extra=()):
        selection,original,output = paths
        with patch('sys.argv',['complete','--selection',str(selection),'--original-selection',str(original),'--output',str(output),*extra]),contextlib.redirect_stdout(io.StringIO()):
            main()

    def test_whole_atomic_hole_uses_compatible_secondary_and_resume_checks_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            self.invoke(paths)
            with np.load(paths[2]/'regions_and_decisions.npz') as result:
                np.testing.assert_array_equal(result['labels'],[2,1,2])
                np.testing.assert_array_equal(result['atom_color_offsets'][1],[20,20,20])
                self.assertFalse(result['feasible'][1,2])
            self.invoke(paths)
            (paths[2]/'regions_and_decisions.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                self.invoke(paths)

    def test_corrupted_parent_is_rejected_before_computation(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.fixture(Path(directory))
            (paths[0]/'regions_and_decisions.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                self.invoke(paths)

    def test_stricter_export_rejection_cannot_reselect_same_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.fixture(root)
            self.invoke(paths)
            validation = root/'validated'
            validation.mkdir()
            glb = validation/'chunk_007_photo_native.glb'
            glb.write_bytes(b'verified fixture')
            (validation/'report.json').write_text(json.dumps({'glb_sha256':hash_file(glb),
                'rejected_atomic_sources':[{'atom':1,'label':1},{'atom':1,'label':1}]}))
            np.savez_compressed(validation/'decisions.npz',atom_labels=np.array([2,0,2]),face_atom=np.arange(3))
            self.invoke((paths[2],paths[1],root/'feedback'),['--validated-export',str(validation)])
            with np.load(root/'feedback/regions_and_decisions.npz') as state:
                self.assertEqual(state['labels'][1],0)
                np.testing.assert_array_equal(state['atom_color_offsets'][1],[0,0,0])
                np.testing.assert_array_equal(state['source_rejections'],[[1,1]])
