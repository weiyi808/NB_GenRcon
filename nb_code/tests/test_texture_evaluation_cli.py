import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from nb_code.evaluate_texture_observations import evaluate
from nb_code.texture_reliability.protocol_v2 import hash_file


class EvaluationCliTests(unittest.TestCase):
    def fixture(self,root):
        render = root/'render'
        render.mkdir()
        raw = root/'photo.png'
        Image.fromarray(np.full((2,2,3),100,np.uint8)).save(raw)
        for suffix in ('photo_native','original_prior','previous_best'):
            Image.fromarray(np.full((2,2,3),100,np.uint8)).save(render/f'camera026_{suffix}.png')
        np.savez_compressed(render/'camera026_evidence.npz',visible=np.ones((2,2),bool),
            source_camera=np.array([[0,0],[-1,-1]]),source_pixel=np.zeros((2,2,2)))
        manifest = {'part':'chunk_006','annotations_used_in_render':False,'inputs':{'images':{'26':hash_file(raw),'0':hash_file(raw)}},
            'files':{p.name:hash_file(p) for p in render.iterdir()}}
        (render/'evidence_manifest.json').write_text(json.dumps(manifest))
        book = {'schema_version':1,'role':'evaluation_only','review_status':'machine_proposed_not_ground_truth',
            'images':{'26':{'image_sha256':hash_file(raw),'image_size':[2,2],'surface_regions':[],
                'text_regions':[{'id':'word','parts':['chunk_006'],'transcript':'AB','quad_norm':[[0,0],[1,0],[1,1],[0,1]]}]}}}
        annotations = root/'annotations.json'
        annotations.write_text(json.dumps(book))
        cameras = [SimpleNamespace(index=i,image_path=raw,width=2,height=2) for i in (0,26)]
        args = SimpleNamespace(annotations=annotations,render=render,part='chunk_006',allow_provisional=True,
            output=root/'output',scene_dir=root,no_ocr=True,complete_threshold=.98)
        return args,cameras

    def test_real_cli_preserves_unknown_surface_and_unavailable_baseline_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            args,cameras = self.fixture(Path(temporary))
            with patch('nb_code.evaluate_texture_observations.load_camera_bundle',return_value=SimpleNamespace(cameras=cameras)),contextlib.redirect_stdout(io.StringIO()):
                evaluate(args)
            report = json.loads((args.output/'report.json').read_text())
            self.assertTrue(report['provisional'])
            self.assertFalse(report['quality_gate_passed'])
            self.assertEqual(report['summary']['current']['text_region_coverage'],.5)
            self.assertEqual(report['summary']['current']['surface']['wrong_surface_upper_bound'],1.)
            self.assertIsNone(report['summary']['previous_best']['text_region_coverage'])
            self.assertEqual(report['required_source_cameras'][0]['camera'],0)
            self.assertEqual(report['required_source_cameras'][0]['accepted_pixels'],2)

    def test_strict_mode_rejects_machine_proposals_without_writing_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            args,_ = self.fixture(Path(temporary))
            args.allow_provisional = False
            with self.assertRaisesRegex(ValueError,'independent review'):
                evaluate(args)
            self.assertFalse(args.output.exists())

    def test_reviewed_header_cannot_silently_approve_unreviewed_surface_polygons(self):
        with tempfile.TemporaryDirectory() as temporary:
            args,_ = self.fixture(Path(temporary))
            book = json.loads(args.annotations.read_text())
            book.update(review_status='reviewed',reviewer='independent reviewer',surface_dictionary={'1':'wall'})
            book['images']['26']['surface_regions'] = [{'surface_id':1,'reviewed':False,
                'polygon_norm':[[0,0],[1,0],[1,1],[0,1]]}]
            args.annotations.write_text(json.dumps(book))
            with self.assertRaisesRegex(ValueError,'surface polygons'):
                evaluate(args)
