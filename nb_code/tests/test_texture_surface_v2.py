import unittest
import numpy as np

from nb_code.texture_reliability.surface_v2 import build_surfaces
from nb_code.texture_reliability.details_v2 import DetailProposal, partition_atoms


def wall():
    vertices = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[2,0,0],[2,1,0]],np.float32)
    faces = np.array([[0,1,2],[0,2,3],[1,4,5],[1,5,2]],np.int32)
    return vertices,faces


class SurfaceTests(unittest.TestCase):
    def test_generic_edge_box_does_not_lock_an_occluded_background_into_one_atom(self):
        vertices,faces = wall()
        graph = build_surfaces(vertices,faces)
        proposal = DetailProposal(2,'edge',np.arange(4),.3,kind='input_edge_region')
        atoms = partition_atoms(graph,[proposal],cell_size=.1)
        self.assertEqual(len(atoms.area),4)
        self.assertTrue(atoms.is_detail.all())
        self.assertFalse(atoms.is_text.any())

    def test_small_edge_cannot_cut_a_lower_score_text_proposal(self):
        vertices,faces = wall()
        graph = build_surfaces(vertices,faces)
        proposals = [DetailProposal(2,'word',np.arange(4),.1),
            DetailProposal(3,'edge',np.array([0]),.99,kind='input_edge_region')]
        atoms = partition_atoms(graph,proposals,cell_size=.1)
        self.assertEqual(len(atoms.area),1)
        self.assertTrue(atoms.is_text[0])

    def test_noninteger_or_overflowing_faces_are_not_silently_cast(self):
        vertices,faces = wall()
        for bad in (faces.astype(float)+.1,faces.astype(np.int64)+2**32):
            with self.assertRaises(ValueError):
                build_surfaces(vertices,bad)

    def test_uv_seam_connectivity_does_not_mutate_source(self):
        vertices,faces = wall()
        split = vertices[faces].reshape(-1,3).copy()
        split_faces = np.arange(12,dtype=np.int32).reshape(-1,3)
        before = split.copy()
        result = build_surfaces(split,split_faces)
        self.assertEqual(len(np.unique(result.face_surface)),1)
        np.testing.assert_array_equal(split,before)

    def test_degenerate_face_stays_and_far_points_do_not_weld(self):
        vertices,faces = wall()
        faces = np.vstack([faces,[0,0,0]]).astype(np.int32)
        base = build_surfaces(vertices,faces)
        hinted = build_surfaces(vertices,faces,points=vertices+100.)
        np.testing.assert_array_equal(base.face_surface,hinted.face_surface)
        self.assertEqual(len(base.face_area),5)
        self.assertEqual(base.face_area[-1],0.)
        self.assertFalse(hinted.point_supported.any())

    def test_word_is_not_split_by_background_grid(self):
        vertices,faces = wall()
        graph = build_surfaces(vertices,faces)
        proposal = DetailProposal(2,'word',np.arange(4),.9)
        atoms = partition_atoms(graph,[proposal],cell_size=.1)
        self.assertEqual(len(atoms.area),1)
        self.assertTrue(atoms.is_detail[0])
        self.assertAlmostEqual(atoms.area.sum(),2.)

    def test_same_camera_distinct_words_remain_separate(self):
        vertices,faces = wall()
        graph = build_surfaces(vertices,faces)
        proposals = [DetailProposal(2,'a',np.array([0,1]),.9),
                     DetailProposal(2,'b',np.array([2,3]),.9),
                     DetailProposal(3,'large',np.arange(4),.8)]
        atoms = partition_atoms(graph,proposals,cell_size=10.)
        self.assertNotEqual(atoms.face_atom[0],atoms.face_atom[2])
        self.assertEqual(atoms.face_atom[0],atoms.face_atom[1])

    def test_detail_never_bridges_disconnected_surfaces(self):
        vertices,faces = wall()
        vertices = np.vstack([vertices,vertices+[0,0,1]]).astype(np.float32)
        faces = np.vstack([faces,faces+6]).astype(np.int32)
        graph = build_surfaces(vertices,faces)
        atoms = partition_atoms(graph,[DetailProposal(0,'box',np.arange(8),1.)],10.)
        self.assertEqual(len(atoms.area),2)


if __name__ == '__main__':
    unittest.main()
