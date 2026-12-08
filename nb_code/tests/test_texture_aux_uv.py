import tempfile
import unittest
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from pygltflib import GLTF2

from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv


class AuxiliaryUvTests(unittest.TestCase):
    def test_color_uses_photo_uv_but_roughness_keeps_original_uv(self):
        from trimesh.visual.material import PBRMaterial
        from trimesh.visual.texture import TextureVisuals
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.glb'
            vertices = np.array([[0,0,0],[1,0,0],[0,1,0]],float)
            mesh = trimesh.Trimesh(vertices,[[0,1,2]],process=False)
            uv0 = np.array([[0,0],[1,0],[0,1]],float)
            mesh.visual = TextureVisuals(uv=uv0,material=PBRMaterial(
                baseColorTexture=Image.new('RGB',(4,4),'red'),
                metallicRoughnessTexture=Image.new('RGB',(4,4),'blue')))
            scene = trimesh.Scene()
            scene.add_geometry(mesh,geom_name='photo',node_name='photo')
            scene.export(path)
            uv1 = np.array([[.1,.2],[.9,.2],[.1,.9]],np.float32)
            attach_auxiliary_uv(path,{'photo':uv1})
            gltf = GLTF2().load(str(path))
            primitive = gltf.meshes[0].primitives[0]
            material = gltf.materials[primitive.material].pbrMetallicRoughness
            self.assertEqual(material.baseColorTexture.texCoord,0)
            self.assertEqual(material.metallicRoughnessTexture.texCoord,1)
            accessor = gltf.accessors[primitive.attributes.TEXCOORD_1]
            view = gltf.bufferViews[accessor.bufferView]
            stored = np.frombuffer(gltf.binary_blob(),'<f4',count=6,offset=view.byteOffset).reshape(3,2)
            expected = uv1.copy()
            expected[:,1] = 1-expected[:,1]
            np.testing.assert_allclose(stored,expected)
            loaded = trimesh.load(path,force='scene',process=False).geometry['photo']
            np.testing.assert_allclose(loaded.vertices,vertices)
            np.testing.assert_array_equal(loaded.faces,[[0,1,2]])


if __name__ == '__main__':
    unittest.main()
