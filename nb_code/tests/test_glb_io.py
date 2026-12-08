"""Tests for stable GLB geometry and material loading."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from nb_code.texture_projection import glb_io
from nb_code.texture_projection.glb_io import load_glb_scene


class LoadGlbSceneTests(unittest.TestCase):
    @staticmethod
    def _textured_triangle(
        material: PBRMaterial,
        x_offset: float = 0.0,
    ) -> trimesh.Trimesh:
        vertices = np.array(
            [
                [x_offset, 0.0, 0.0],
                [x_offset + 1.0, 0.0, 0.0],
                [x_offset, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        return trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            visual=TextureVisuals(uv=uv, material=material),
            process=False,
        )

    def test_loads_triangle_uvs_and_base_color_texture(self) -> None:
        texture = Image.new("RGBA", (4, 4), (32, 64, 128, 255))
        material = PBRMaterial(
            baseColorTexture=texture,
            metallicFactor=0.7,
            roughnessFactor=0.2,
        )
        mesh = self._textured_triangle(material)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            trimesh.Scene({"triangle": mesh}).export(path)

            loaded = load_glb_scene(path)

        self.assertEqual(len(loaded.parts), 1)
        part = loaded.parts[0]
        self.assertEqual(part.face_offset, 0)
        self.assertEqual(part.face_count, 1)
        self.assertEqual(part.uv.shape, (3, 2))
        self.assertEqual(part.base_color.size, (4, 4))
        self.assertEqual(part.base_color.getpixel((0, 0)), (32, 64, 128, 255))
        self.assertAlmostEqual(part.material.metallicFactor, 0.7)
        self.assertAlmostEqual(part.material.roughnessFactor, 0.2)
        self.assertFalse(part.vertices_world.flags.writeable)
        self.assertFalse(part.faces.flags.writeable)

    def test_rejects_invalid_face_indices_before_normal_computation(self) -> None:
        for faces, message in (
            (np.array([[-1, 1, 2]]), "negative"),
            (np.array([[0, 1, 3]]), "vertex count"),
        ):
            with self.subTest(faces=faces.tolist()):
                with self.assertRaisesRegex(ValueError, message):
                    glb_io._validate_faces(faces, vertex_count=3, geometry_name="bad")

    def test_rejects_geometry_without_per_vertex_uvs(self) -> None:
        mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces=[[0, 1, 2]],
            process=False,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            trimesh.Scene({"no_uv": mesh}).export(path)

            with self.assertRaisesRegex(ValueError, "per-vertex UV"):
                load_glb_scene(path)

    def test_preserves_part_order_offsets_and_world_transforms(self) -> None:
        first = self._textured_triangle(
            PBRMaterial(baseColorFactor=[0.25, 0.5, 0.75, 1.0])
        )
        second = self._textured_triangle(
            PBRMaterial(baseColorFactor=[255, 128, 0, 255]),
            x_offset=2.0,
        )
        scene = trimesh.Scene()
        scene.add_geometry(
            first,
            geom_name="z_part",
            node_name="z_node",
            transform=trimesh.transformations.translation_matrix([4.0, 0.0, 0.0]),
        )
        scene.add_geometry(second, geom_name="a_part", node_name="a_node")

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            scene.export(path)

            loaded = load_glb_scene(path)

        graph_geometry_order = [
            loaded.trimesh_scene.graph[node][1]
            for node in loaded.trimesh_scene.graph.nodes_geometry
        ]
        self.assertEqual([part.name for part in loaded.parts], graph_geometry_order)
        self.assertEqual(
            [(part.vertex_offset, part.face_offset) for part in loaded.parts],
            [(0, 0), (3, 1)],
        )
        self.assertEqual((loaded.vertex_count, loaded.face_count), (6, 2))
        parts_by_name = {part.name: part for part in loaded.parts}
        np.testing.assert_allclose(
            parts_by_name["z_part"].vertices_world[0],
            [4.0, 0.0, 0.0],
        )
        self.assertEqual(parts_by_name["z_part"].base_color.size, (1, 1))
        self.assertEqual(
            parts_by_name["z_part"].base_color.getpixel((0, 0)),
            (64, 128, 191, 255),
        )

    def test_loads_each_instance_in_graph_order_with_geometry_name(self) -> None:
        mesh = self._textured_triangle(PBRMaterial(baseColorFactor=[255, 255, 255, 255]))
        scene = trimesh.Scene()
        scene.add_geometry(
            mesh,
            geom_name="shared",
            node_name="near_node",
            transform=trimesh.transformations.translation_matrix([1.0, 0.0, 0.0]),
        )
        scene.graph.update(
            frame_to="far_node",
            matrix=trimesh.transformations.translation_matrix([5.0, 0.0, 0.0]),
            geometry="shared",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            scene.export(path)

            loaded = load_glb_scene(path)

        self.assertEqual([part.name for part in loaded.parts], ["shared", "shared"])
        self.assertEqual(
            [(part.vertex_offset, part.face_offset) for part in loaded.parts],
            [(0, 0), (3, 1)],
        )
        expected_x_by_node = {"near_node": 1.0, "far_node": 5.0}
        for node_name, part in zip(
            loaded.trimesh_scene.graph.nodes_geometry,
            loaded.parts,
        ):
            np.testing.assert_allclose(
                part.vertices_world[0],
                [expected_x_by_node[node_name], 0.0, 0.0],
            )
        self.assertEqual(len(loaded.trimesh_scene.graph.geometry_nodes["shared"]), 2)
        first, second = loaded.parts
        self.assertIs(first.faces, second.faces)
        self.assertIs(first.uv, second.uv)
        self.assertIs(first.base_color, second.base_color)
        self.assertIsNot(first.vertices_world, second.vertices_world)
        self.assertIsNot(first.normals_world, second.normals_world)
        self.assertFalse(first.faces.flags.writeable)
        self.assertFalse(first.uv.flags.writeable)

    def test_owned_snapshots_do_not_follow_source_mutation(self) -> None:
        texture = Image.new("RGBA", (2, 2), (10, 20, 30, 255))
        mesh = self._textured_triangle(PBRMaterial(baseColorTexture=texture))
        scene = trimesh.Scene()
        scene.add_geometry(mesh, geom_name="triangle", node_name="triangle_node")

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            path.touch()
            with patch(
                "nb_code.texture_projection.glb_io.trimesh.load",
                return_value=scene,
            ):
                loaded = load_glb_scene(path)

        part = loaded.parts[0]
        expected_vertices = part.vertices_world.copy()
        expected_faces = part.faces.copy()
        expected_normals = part.normals_world.copy()
        expected_uv = part.uv.copy()
        source = loaded.trimesh_scene.geometry["triangle"]
        source_normals = source.vertex_normals
        source_normals.setflags(write=True)
        source.vertices[0] = [100.0, 100.0, 100.0]
        source.faces[0, 0] = 2
        source_normals[:] = 0.0
        source.visual.uv[0] = [0.5, 0.5]
        source.visual.material.baseColorTexture.putpixel((0, 0), (255, 0, 0, 255))

        np.testing.assert_array_equal(part.vertices_world, expected_vertices)
        np.testing.assert_array_equal(part.faces, expected_faces)
        np.testing.assert_array_equal(part.normals_world, expected_normals)
        np.testing.assert_array_equal(part.uv, expected_uv)
        self.assertEqual(part.base_color.getpixel((0, 0)), (10, 20, 30, 255))

    def test_hierarchical_nonuniform_transform_updates_vertices_and_normals(self) -> None:
        mesh = trimesh.Trimesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
            faces=[[0, 1, 2]],
            visual=TextureVisuals(
                uv=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                material=PBRMaterial(baseColorFactor=[255, 255, 255, 255]),
            ),
            process=False,
        )
        scene = trimesh.Scene()
        rotation = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 0, 1])
        scene.graph.update(frame_to="rotated_parent", matrix=rotation)
        scene.add_geometry(
            mesh,
            geom_name="triangle",
            node_name="scaled_child",
            parent_node_name="rotated_parent",
            transform=np.diag([2.0, 3.0, 4.0, 1.0]),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            path.touch()
            with patch(
                "nb_code.texture_projection.glb_io.trimesh.load",
                return_value=scene,
            ):
                part = load_glb_scene(path).parts[0]

        np.testing.assert_allclose(part.vertices_world[1], [0.0, 2.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(part.normals_world[0], [0.8, 0.0, 0.6], atol=1e-12)

    def test_repairs_zero_vertex_normals_from_incident_faces(self) -> None:
        vertices = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        normals = np.zeros((3, 3), dtype=np.float64)

        repaired = glb_io._repair_zero_vertex_normals(vertices, faces, normals)

        np.testing.assert_allclose(repaired, [[0.0, 0.0, 1.0]] * 3)
        self.assertFalse(repaired.flags.writeable)

    def test_part_order_follows_graph_nodes_not_geometry_dictionary(self) -> None:
        material = PBRMaterial(baseColorFactor=[255, 255, 255, 255])
        scene = trimesh.Scene()
        scene.geometry["dict_first"] = self._textured_triangle(material)
        scene.geometry["dict_second"] = self._textured_triangle(material, x_offset=2.0)
        scene.graph.update(frame_to="second_node", geometry="dict_second")
        scene.graph.update(frame_to="first_node", geometry="dict_first")

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scene.glb"
            scene.export(path)
            raw = trimesh.load(path, force="scene", process=False)
            graph_geometry_order = [raw.graph[node][1] for node in raw.graph.nodes_geometry]
            raw.geometry = dict(reversed(list(raw.geometry.items())))
            self.assertNotEqual(list(raw.geometry), graph_geometry_order)

            with patch(
                "nb_code.texture_projection.glb_io.trimesh.load",
                return_value=raw,
            ):
                loaded = load_glb_scene(path)

        self.assertEqual([part.name for part in loaded.parts], graph_geometry_order)
        self.assertIs(loaded.trimesh_scene, raw)


if __name__ == "__main__":
    unittest.main()
