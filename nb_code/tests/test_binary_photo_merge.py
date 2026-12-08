import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh
from pygltflib import GLTF2, Sampler

from nb_code.merge_photo_scene_binary import merge_photo_scene_binary
import nb_code.merge_photo_scene_binary as binary_merge
from nb_code.merge_photo_scene import read_auxiliary_uv, read_texture_bindings, _binding_contract
from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv
from nb_code.texture_reliability.protocol_v2 import hash_file


class BinaryPhotoMergeTests(unittest.TestCase):
    def test_finalization_change_between_parse_and_hash_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            status,_=self.fixture(root)
            original_hash=binary_merge.hash_file
            changed=False
            def race(path):
                nonlocal changed
                if Path(path)==status and not changed:
                    changed=True
                    data=json.loads(status.read_text());data['status']='incomplete'
                    status.write_text(json.dumps(data))
                return original_hash(path)
            with patch.object(binary_merge,'hash_file',side_effect=race),self.assertRaises(ValueError):
                merge_photo_scene_binary(status,root/'race.glb')
            self.assertFalse((root/'race.glb').exists())

    def test_copied_bytes_must_match_pinned_source_even_if_path_is_restored(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            status,outputs=self.fixture(root)
            source=Path(next(iter(outputs.values()))['glb'])
            original=source.read_bytes()
            real_read,real_hash=binary_merge.read_glb,binary_merge.hash_file
            changed=False
            source_hash_calls=0
            def read(path):
                nonlocal changed
                if Path(path)==source and not changed:
                    changed=True
                    altered=bytearray(original);altered[-1]^=1;source.write_bytes(altered)
                return real_read(path)
            def digest(path):
                nonlocal source_hash_calls
                if Path(path)==source:
                    source_hash_calls+=1
                    if source_hash_calls>1:
                        source.write_bytes(original)
                return real_hash(path)
            try:
                with patch.object(binary_merge,'read_glb',side_effect=read),\
                     patch.object(binary_merge,'hash_file',side_effect=digest),self.assertRaises(ValueError):
                    merge_photo_scene_binary(status,root/'race.glb')
            finally:
                source.write_bytes(original)
            self.assertFalse((root/'race.glb').exists())

    def fixture(self, root):
        outputs = {}
        for i in range(2):
            name = f'chunk_{i:03d}_camera000'
            mesh = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]],
                vertex_normals=np.tile([0,0,1.],(3,1)), process=False,
                visual=trimesh.visual.texture.TextureVisuals(uv=[[0,0],[1,0],[0,1]],
                    material=trimesh.visual.material.PBRMaterial(name=name,
                        baseColorTexture=Image.new('RGB',(2,2),(40+i,100,200)),
                        normalTexture=Image.new('RGB',(2,2),(128,128,255)))))
            scene = trimesh.Scene()
            transform = np.eye(4)
            transform[0,3] = i*3
            scene.add_geometry(mesh,geom_name=name,node_name=name,transform=transform)
            path = root/f'{i}.glb'
            scene.export(path)
            attach_auxiliary_uv(path,{name:np.array([[.1,.2],[.3,.4],[.5,.6]])})
            g = GLTF2().load(str(path))
            material = g.materials[0]
            material.normalTexture.scale = .5
            material.normalTexture.extensions = {'KHR_texture_transform':{'texCoord':1,'offset':[.1,.2]}}
            g.extensionsUsed = ['KHR_texture_transform']
            g.samplers.append(Sampler(wrapS=33071,wrapT=33648,magFilter=9728,minFilter=9728))
            g.textures[material.normalTexture.index].sampler = len(g.samplers)-1
            g.save_binary(str(path))
            report = root/f'{i}.json'
            report.write_text(json.dumps(dict(glb_sha256=hash_file(path),faces=1,
                geometry_preserved=True,material_partition_disjoint=True)))
            outputs[f'chunk_{i:03d}'] = dict(glb=str(path),report=str(report),glb_sha256=hash_file(path))
        status = root/'finalization.json'
        status.write_text(json.dumps(dict(status='complete',parts=list(outputs),outputs=outputs)))
        return status, outputs

    def test_stream_merge_preserves_geometry_images_aux_uv_and_material_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            status, outputs = self.fixture(root)
            expected = {}
            bindings = {}
            uv = {}
            for entry in outputs.values():
                scene = trimesh.load(entry['glb'],force='scene',process=False)
                for node in scene.graph.nodes_geometry:
                    matrix,name = scene.graph[node]
                    m = scene.geometry[name]
                    expected[name] = (trimesh.transform_points(m.vertices,matrix),
                        np.asarray(m.visual.material.baseColorTexture).copy())
                bindings.update(read_texture_bindings(entry['glb']))
                uv.update(read_auxiliary_uv(entry['glb']))
            target = root/'merged.glb'
            with patch('trimesh.load',side_effect=AssertionError('merge must not decode full meshes or textures')):
                result = merge_photo_scene_binary(status,target)
            self.assertEqual(result['faces'],2)
            self.assertTrue(result['binary_payloads_preserved'])
            actual = trimesh.load(target,force='scene',process=False)
            self.assertEqual(set(actual.geometry),set(expected))
            for node in actual.graph.nodes_geometry:
                matrix,name = actual.graph[node]
                mesh = actual.geometry[name]
                np.testing.assert_allclose(trimesh.transform_points(mesh.vertices,matrix),expected[name][0])
                np.testing.assert_array_equal(np.asarray(mesh.visual.material.baseColorTexture),expected[name][1])
            actual_uv = read_auxiliary_uv(target)
            actual_bindings = read_texture_bindings(target)
            for name in expected:
                np.testing.assert_array_equal(actual_uv[name],uv[name])
                self.assertEqual(_binding_contract(actual_bindings[name]),_binding_contract(bindings[name]))
            with self.assertRaises(FileExistsError):
                merge_photo_scene_binary(status,target)

    def test_modified_source_or_duplicate_geometry_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            status, outputs = self.fixture(root)
            source = Path(next(iter(outputs.values()))['glb'])
            source.write_bytes(source.read_bytes()+b'changed')
            with self.assertRaises(ValueError):
                merge_photo_scene_binary(status,root/'bad.glb')
            self.assertFalse((root/'bad.glb').exists())


if __name__ == '__main__':
    unittest.main()
