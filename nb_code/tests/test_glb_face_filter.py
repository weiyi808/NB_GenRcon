from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pygltflib import GLTF2
import trimesh
from trimesh.visual.material import PBRMaterial

from nb_code.merge_photo_scene import read_auxiliary_uv, read_texture_bindings, _binding_contract
from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv
from nb_code.texture_reliability.glb_filter import filter_glb_faces, primitive_indices


class GlbFaceFilterTests(unittest.TestCase):
    def fixture(self, root):
        scene = trimesh.Scene()
        for name in ['front', 'other']:
            mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                faces=[[0, 1, 2], [0, 2, 3]], process=False,
                visual=trimesh.visual.texture.TextureVisuals(
                    uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
                    material=PBRMaterial(baseColorTexture=Image.new('RGB', (2, 2), 'red'),
                                         normalTexture=Image.new('RGB', (2, 2), (128, 128, 255)))))
            scene.add_geometry(mesh, geom_name=name, node_name=name,
                               transform=trimesh.transformations.translation_matrix([0, 0, 2]))
        path = root / 'source.glb'
        scene.export(path)
        attach_auxiliary_uv(path, {name:np.array([[.1, .2], [.3, .4], [.5, .6], [.7, .8]], np.float32)
                                  for name in ['front', 'other']})
        return path

    def test_filters_indices_without_rewriting_vertex_uv_or_material_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            original = GLTF2().load(str(source))
            original_uv = read_auxiliary_uv(source)
            bindings = read_texture_bindings(source)
            output = root / 'filtered.glb'
            result = filter_glb_faces(source, output,
                                      {'front':np.array([True, False]), 'other':np.array([False, False])})
            filtered = GLTF2().load(str(output))
            self.assertEqual(result['faces_before'], 4)
            self.assertEqual(result['faces_after'], 1)
            self.assertEqual(result['removed_faces'], 3)
            self.assertEqual([mesh.name for mesh in filtered.meshes], ['front'])
            self.assertEqual(filtered.binary_blob()[:len(original.binary_blob())], original.binary_blob())
            np.testing.assert_array_equal(primitive_indices(filtered, filtered.meshes[0].primitives[0]),
                                           primitive_indices(original, original.meshes[0].primitives[0])[:3])
            np.testing.assert_array_equal(read_auxiliary_uv(output)['front'], original_uv['front'])
            self.assertEqual(_binding_contract(read_texture_bindings(output)['front']),
                             _binding_contract(bindings['front']))
            before = trimesh.load(source, force='scene', process=False)
            after = trimesh.load(output, force='scene', process=False)
            np.testing.assert_allclose(before.graph['front'][0], after.graph['front'][0])
            self.assertIsNone(next(node for node in filtered.nodes if node.name == 'other').mesh)
            with self.assertRaises(FileExistsError):
                filter_glb_faces(source, output, {'front':np.ones(2, bool), 'other':np.ones(2, bool)})

    def test_invalid_masks_and_removing_entire_scene_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            for masks in [{'front':np.ones(2, bool)},
                          {'front':np.ones(1, bool), 'other':np.ones(2, bool)},
                          {'front':np.ones(2, int), 'other':np.ones(2, bool)},
                          {'front':np.zeros(2, bool), 'other':np.zeros(2, bool)}]:
                with self.assertRaises(ValueError):
                    filter_glb_faces(source, root/'invalid.glb', masks)
                self.assertFalse((root/'invalid.glb').exists())

    def test_publication_never_replaces_a_concurrent_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            output = root / 'race.glb'
            original_save = GLTF2.save_binary

            def raced_save(gltf, path):
                original_save(gltf, path)
                output.write_bytes(b'concurrent caller file')

            with patch.object(GLTF2, 'save_binary', raced_save):
                with self.assertRaises(FileExistsError):
                    filter_glb_faces(source, output, {'front':np.array([True, False]), 'other':np.ones(2, bool)})
            self.assertEqual(output.read_bytes(), b'concurrent caller file')
            self.assertFalse(output.with_suffix('.report.json').exists())

    def test_changed_source_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.fixture(root)
            output = root / 'changed.glb'
            original_save = GLTF2.save_binary

            def mutate_source(gltf, path):
                original_save(gltf, path)
                source.write_bytes(b'changed by another producer')

            with patch.object(GLTF2, 'save_binary', mutate_source):
                with self.assertRaisesRegex(ValueError, 'Source changed'):
                    filter_glb_faces(source, output, {'front':np.array([True, False]), 'other':np.ones(2, bool)})
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix('.report.json').exists())
