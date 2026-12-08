from types import SimpleNamespace
import unittest

from nb_code.audit_texture_track_support import guard_config
from nb_code.texture_reliability.protocol_v2 import fingerprint


class TrackAuditConfigTests(unittest.TestCase):
    def test_reprojection_threshold_changes_selection_identity(self):
        args = SimpleNamespace(depth_rtol=.02, min_points=16, min_cameras=3,
                               contradiction_fraction=.8, max_reprojection_error=2.)
        original = guard_config(args)
        args.max_reprojection_error = 1.
        changed = guard_config(args)
        self.assertNotEqual(fingerprint(original), fingerprint(changed))
        self.assertEqual(original['max_reprojection_error'], 2.)
