import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial

from nb_code.merge_photo_scene import merge_photo_scene, read_auxiliary_uv
from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_projection.atlas_baker import AtomicWriteError


class PhotoSceneMergeTests(unittest.TestCase):
    def test_merge_preserves_geometry_materials_and_auxiliary_uv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            outputs = {}
            expected_uv = {}
            for i in range(2):
                part = f'chunk_{i:03d}'
                name = part+'_camera000'
                material = PBRMaterial(name=name, baseColorTexture=Image.new('RGB',(2,2),'red'),
                                       normalTexture=Image.new('RGB',(2,2),(128,128,255)))
                mesh = trimesh.Trimesh(vertices=np.array([[0,0,0],[1,0,0],[0,1,0]])+[i*3,0,0],
                    faces=[[0,1,2]], vertex_normals=np.tile([0.,1.,0.],(3,1)), process=False,
                    visual=trimesh.visual.texture.TextureVisuals(uv=[[0,0],[1,0],[0,1]],material=material))
                scene = trimesh.Scene()
                scene.add_geometry(mesh,geom_name=name,node_name=name)
                glb = root/f'{part}.glb'
                scene.export(glb)
                auxiliary = np.array([[.1,.2],[.3,.4],[.5,.6]],np.float32)
                attach_auxiliary_uv(glb,{name:auxiliary})
                from pygltflib import GLTF2, Sampler
                source_gltf = GLTF2().load(str(glb))
                source_gltf.materials[0].normalTexture.texCoord = i
                source_gltf.materials[0].normalTexture.scale = .5
                source_gltf.materials[0].normalTexture.extensions = {
                    'KHR_texture_transform': {'texCoord':i,'offset':[.1,.2]}}
                source_gltf.extensionsUsed = ['KHR_texture_transform']
                texture_id = source_gltf.materials[0].normalTexture.index
                source_gltf.textures[texture_id].sampler = len(source_gltf.samplers)
                source_gltf.samplers.append(Sampler(wrapS=33071,wrapT=33648,magFilter=9728,minFilter=9728))
                source_gltf.save_binary(str(glb))
                expected_uv.update(read_auxiliary_uv(glb))
                report = root/f'{part}.json'
                report.write_text(json.dumps({'glb_sha256':hash_file(glb),'faces':1,
                                               'geometry_preserved':True,'material_partition_disjoint':True}))
                outputs[part] = {'glb':str(glb),'report':str(report),'glb_sha256':hash_file(glb)}
            status = root/'finalization.json'
            status.write_text(json.dumps({'status':'complete','parts':list(outputs),'outputs':outputs}))
            output = root/'merged.glb'
            result = merge_photo_scene(status,output)
            self.assertEqual(result['faces'],2)
            scene = trimesh.load(output,force='scene',process=False)
            self.assertEqual(len(scene.geometry),2)
            for mesh in scene.geometry.values():
                np.testing.assert_allclose(mesh.vertex_normals,np.tile([0.,1.,0.],(3,1)),atol=1e-7)
            actual_uv = read_auxiliary_uv(output)
            for name,uv in expected_uv.items():
                np.testing.assert_allclose(actual_uv[name],uv,atol=1e-7)
            self.assertTrue(result['auxiliary_uv_preserved'])
            from pygltflib import GLTF2
            merged = GLTF2().load(str(output))
            for mesh in merged.meshes:
                material = merged.materials[mesh.primitives[0].material]
                expected_coord = 0 if mesh.name.startswith('chunk_000') else 1
                self.assertEqual(material.normalTexture.texCoord,expected_coord)
                self.assertEqual(material.normalTexture.scale,.5)
                self.assertEqual(material.normalTexture.extensions['KHR_texture_transform']['texCoord'],expected_coord)
                sampler = merged.samplers[merged.textures[material.normalTexture.index].sampler]
                self.assertEqual((sampler.wrapS,sampler.wrapT),(33071,33648))
                self.assertEqual(material.pbrMetallicRoughness.baseColorTexture.texCoord,0)
            with self.assertRaises(FileExistsError):
                merge_photo_scene(status,output)
            original_export = trimesh.exchange.gltf.export_glb
            sidecar_target = root/'sidecar.glb'
            sidecar = sidecar_target.with_suffix('.report.json')
            sidecar.write_bytes(b'caller report')
            with self.assertRaises(FileExistsError):
                merge_photo_scene(status,sidecar_target)
            self.assertEqual(sidecar.read_bytes(),b'caller report')
            race_target = root/'race.glb'
            def race_after_check(*args,**kwargs):
                result = original_export(*args,**kwargs)
                race_target.write_bytes(b'race winner')
                return result
            with patch('trimesh.exchange.gltf.export_glb',side_effect=race_after_check):
                with self.assertRaises(FileExistsError):
                    merge_photo_scene(status,race_target)
            self.assertEqual(race_target.read_bytes(),b'race winner')
            self.assertFalse(race_target.with_suffix('.report.json').exists())
            def mutate_after_read(*args,**kwargs):
                result = original_export(*args,**kwargs)
                Path(next(iter(outputs.values()))['glb']).write_bytes(b'changed during merge')
                return result
            failed_output = root/'must_not_publish.glb'
            with patch('trimesh.exchange.gltf.export_glb',side_effect=mutate_after_read):
                with self.assertRaises(AtomicWriteError):
                    merge_photo_scene(status,failed_output)
            self.assertFalse(failed_output.exists())


if __name__ == '__main__':
    unittest.main()
