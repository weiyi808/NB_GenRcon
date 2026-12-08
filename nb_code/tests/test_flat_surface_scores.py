import unittest
from types import SimpleNamespace
import numpy as np
import torch
from nb_code.texture_projection.ply_preview import _visible_face_scores


class FlatSurfaceScoreTests(unittest.TestCase):
    def test_flat_visible_region_is_eligible_with_prior(self):
        vertices = torch.tensor([[-.2,-.2,1], [.2,-.2,1], [0,.2,1]])
        faces = torch.tensor([[0,1,2]], dtype=torch.int32)
        camera = SimpleNamespace(width=64, height=64,
            intrinsics_norm=np.array([[.5,0,.5], [0,.5,.5], [0,0,1]]))
        image = np.full((64,64,3), 128, dtype=np.uint8)
        ids = np.array([0], dtype=np.int32)
        legacy = _visible_face_scores(vertices, faces, ids, camera, image)
        corrected = _visible_face_scores(vertices, faces, ids, camera, image, 1.)
        self.assertEqual(legacy[0], 0.)
        self.assertGreater(corrected[0], 0.)
        behind = vertices.clone()
        behind[:,2] = -1
        self.assertEqual(_visible_face_scores(behind, faces, ids, camera, image, 1.)[0], 0.)
