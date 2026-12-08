import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from nb_code.export_photo_materials import export
from nb_code.texture_reliability.protocol_v2 import hash_file


class ExportIntegrityTests(unittest.TestCase):
    def test_lookahead_respects_camera_id_order_and_mixed_feasibility(self):
        from nb_code.export_photo_materials import expand_rejected_sources
        state = dict(labels=np.array([1,3]),face_atom=np.array([0,0,1]),camera_ids=np.array([8,3,6]),
                     feasible=np.array([[1,1,1,0],[1,1,0,1]],bool))
        cameras = {}
        for i in [3,6,8]:
            pose = np.eye(4)
            pose[0,3] = i
            cameras[i] = SimpleNamespace(extrinsics_c0=pose,intrinsics_norm=np.eye(3),width=32,height=32)
        def check(triangles,pose,*args):
            return np.full(len(triangles),pose[0,3]!=8),np.zeros(len(triangles))
        with patch('nb_code.export_photo_materials.check_photo_faces',side_effect=check) as calls:
            result = expand_rejected_sources([{'atom':0,'label':1},{'atom':1,'label':3}],state,cameras,
                np.zeros((3,3)),np.tile([0,1,2],(3,1)),np.eye(4),object(),1e-5,.25)
        self.assertEqual(result,[{'atom':0,'label':1},{'atom':1,'label':1},{'atom':1,'label':3}])
        self.assertEqual([c.args[1][0,3] for c in calls.call_args_list],[8,3])

    def test_lookahead_rejects_atom_when_only_last_batch_has_bad_face(self):
        from nb_code.export_photo_materials import expand_rejected_sources
        state = dict(labels=np.array([1]),face_atom=np.zeros(30001,int),camera_ids=np.array([0,1]),
                     feasible=np.ones((1,3),bool))
        camera = SimpleNamespace(extrinsics_c0=np.eye(4),intrinsics_norm=np.eye(3),width=32,height=32)
        def check(triangles,*args):
            return np.full(len(triangles),len(triangles)>1),np.zeros(len(triangles))
        with patch('nb_code.export_photo_materials.check_photo_faces',side_effect=check) as calls:
            result = expand_rejected_sources([{'atom':0,'label':1}],state,{0:camera,1:camera},
                np.zeros((3,3)),np.tile([0,1,2],(30001,1)),np.eye(4),object(),1e-5,.25)
        self.assertEqual(result,[{'atom':0,'label':1},{'atom':0,'label':2}])
        self.assertEqual([len(c.args[0]) for c in calls.call_args_list],[30000,1])

    def test_failed_atom_lookahead_checks_other_sources_without_touching_good_atoms(self):
        from nb_code.export_photo_materials import expand_rejected_sources
        state = dict(labels=np.array([1,1]),face_atom=np.array([0,0,1]),camera_ids=np.array([0,1]),feasible=np.ones((2,3),bool))
        cameras = {i:SimpleNamespace(extrinsics_c0=np.eye(4),intrinsics_norm=np.eye(3),width=32,height=32) for i in range(2)}
        rejected = [{'atom':0,'label':1}]
        world = np.zeros((3,3))
        faces = np.tile([0,1,2],(3,1))
        for good,expected in [(np.array([True,False]),[{'atom':0,'label':1},{'atom':0,'label':2}]),
                              (np.array([True,True]),rejected)]:
            with patch('nb_code.export_photo_materials.check_photo_faces',return_value=(good,np.zeros(2))) as check:
                result = expand_rejected_sources(rejected,state,cameras,world,faces,np.eye(4),object(),1e-5,.25)
            self.assertEqual(result,expected)
            self.assertEqual(check.call_count,1)
            self.assertEqual(len(check.call_args.args[0]),2)
        np.testing.assert_array_equal(state['feasible'],np.ones((2,3),bool))

    def test_all_observed_rejected_round_defers_materials_but_keeps_validated_decisions(self):
        with tempfile.TemporaryDirectory() as directory:
            args,bundle = self.fixture(Path(directory))
            args.output = Path(directory)/'deferred'
            args.require_all_sources = False
            path = args.selection/'regions_and_decisions.npz'
            np.savez_compressed(path,labels=np.array([1]),face_atom=np.array([0]),camera_ids=np.array([0]))
            report = json.loads((args.selection/'report.json').read_text())
            report['config'] = {'method':'all-observed-atom-best-quality-v1'}
            report['artifacts'][path.name] = hash_file(path)
            (args.selection/'report.json').write_text(json.dumps(report))
            base = Path(report['base'])/'report.json'
            metadata = json.loads(base.read_text())
            metadata['config']['depth_rtol'] = 1e-5
            base.write_text(json.dumps(metadata))
            camera = bundle.cameras[0]
            camera.extrinsics_c0 = np.eye(4)
            camera.intrinsics_norm = np.eye(3)
            camera.width = camera.height = 32
            part = SimpleNamespace(name='chunk_006',vertices_world=np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]]),
                faces=np.array([[0,1,2]]),vertex_offset=0,vertex_count=3,face_offset=0,face_count=1)
            scene = SimpleNamespace(parts=[part],vertex_count=3,face_count=1)
            with patch('nb_code.export_photo_materials.fingerprint',return_value='cached'),\
                 patch('nb_code.export_photo_materials.load_camera_bundle',return_value=bundle),\
                 patch('nb_code.export_photo_materials.calibration_identity',return_value='calibration'),\
                 patch('nb_code.texture_projection.glb_io.load_glb_scene',return_value=scene),\
                 patch('nb_code.export_photo_materials.ExactVisibility'),\
                 patch('nb_code.export_photo_materials.check_photo_faces',return_value=(np.array([False]),np.array([.1]))),\
                 patch('trimesh.Scene',side_effect=AssertionError('failed round must not package materials')),\
                 contextlib.redirect_stdout(io.StringIO()):
                export(args)
                deferred = args.output
                args.output = Path(directory)/'strict'
                args.require_all_sources = True
                with self.assertRaisesRegex(ValueError, 'strict export'):
                    export(args)
                args.output = deferred
                args.require_all_sources = False
            result = json.loads((args.output/'report.json').read_text())
            self.assertTrue(result['deferred_export'])
            self.assertEqual(result['rejected_atomic_sources'],[{'atom':0,'label':1}])
            self.assertFalse(list(args.output.glob('*.glb')))
            with np.load(args.output/'decisions.npz') as z:
                np.testing.assert_array_equal(z['atom_labels'], [0])
            self.invoke(args,bundle)
            (args.output/'decisions.npz').write_bytes(b'corrupted decisions')
            with self.assertRaises(ValueError):
                self.invoke(args,bundle)

    def fixture(self,root):
        scene,selection,base,output = [root/n for n in ('scene','selection','base','output')]
        for directory in (scene,selection,base,output):
            directory.mkdir()
        (scene/'scene.glb').write_bytes(b'frozen mesh')
        (scene/'chunk_transforms.json').write_bytes(b'frozen transform')
        photo = scene/'photo.png'
        photo.write_bytes(b'frozen photo')
        state = selection/'regions_and_decisions.npz'
        np.savez_compressed(state,labels=np.array([0]),face_atom=np.array([0]),camera_ids=np.array([0]))
        (selection/'report.json').write_text(json.dumps({'base':str(base),'artifacts':{state.name:hash_file(state)}}))
        inputs = {'mesh':hash_file(scene/'scene.glb'),'transforms':hash_file(scene/'chunk_transforms.json'),
            'cameras':'calibration','images':{'0':hash_file(photo)}}
        (base/'report.json').write_text(json.dumps({'config':{'part':'chunk_006'},'inputs':inputs}))
        final = output/'chunk_006_photo_native.glb'
        final.write_bytes(b'cached geometry result')
        decisions = output/'decisions.npz'
        decisions.write_bytes(b'cached attribution result')
        (output/'report.json').write_text(json.dumps({'fingerprint':'cached','glb_sha256':hash_file(final),
            'artifacts':{final.name:hash_file(final),decisions.name:hash_file(decisions)}}))
        args = SimpleNamespace(scene_dir=scene,selection=selection,output=output,max_pixel_error=.25,require_all_sources=True)
        bundle = SimpleNamespace(cameras=[SimpleNamespace(index=0,image_path=photo)],world_to_chunk0=np.eye(4))
        return args,bundle

    def invoke(self,args,bundle):
        with patch('nb_code.export_photo_materials.fingerprint',return_value='cached'),\
             patch('nb_code.export_photo_materials.load_camera_bundle',return_value=bundle),\
             patch('nb_code.export_photo_materials.calibration_identity',return_value='calibration'),\
             patch('nb_code.texture_projection.glb_io.load_glb_scene',side_effect=AssertionError('cache should not load mesh')),\
             contextlib.redirect_stdout(io.StringIO()):
            export(args)

    def test_verified_cached_export_reuses_without_loading_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            self.invoke(*self.fixture(Path(directory)))

    def test_cache_cannot_bypass_changed_mesh_or_photo(self):
        for filename in ('scene.glb','photo.png'):
            with self.subTest(filename=filename),tempfile.TemporaryDirectory() as directory:
                args,bundle = self.fixture(Path(directory))
                (args.scene_dir/filename).write_bytes(b'changed input')
                with self.assertRaises(ValueError):
                    self.invoke(args,bundle)

    def test_cached_attribution_digest_is_checked_not_only_glb(self):
        with tempfile.TemporaryDirectory() as directory:
            args,bundle = self.fixture(Path(directory))
            (args.output/'decisions.npz').write_bytes(b'corrupt attribution')
            with self.assertRaises(ValueError):
                self.invoke(args,bundle)

    def test_fresh_export_rejects_state_changed_since_producer_report(self):
        with tempfile.TemporaryDirectory() as directory:
            args,bundle = self.fixture(Path(directory))
            args.output = Path(directory)/'fresh'
            np.savez_compressed(args.selection/'regions_and_decisions.npz',labels=np.array([1]),face_atom=np.array([0]),camera_ids=np.array([0]))
            with self.assertRaises(ValueError):
                self.invoke(args,bundle)
