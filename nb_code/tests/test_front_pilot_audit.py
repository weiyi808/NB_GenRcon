import unittest

from nb_code.audit_front_pilot import camera_for_depth


class FrontPilotAuditTests(unittest.TestCase):
    def test_index_and_embedded_filename_are_distinct_hypotheses(self):
        locations = [{'index':'0000', 'frames':[{'type':'depth', 'name':'depth_0003.exr'}]},
                     {'index':'0003', 'frames':[{'type':'depth', 'name':'depth_0000.exr'}]}]
        self.assertEqual(camera_for_depth(locations, 'depth_0000.exr', 'index')['index'], '0000')
        self.assertEqual(camera_for_depth(locations, 'depth_0000.exr', 'filename')['index'], '0003')
        self.assertIsNone(camera_for_depth(locations, 'depth_0001.exr', 'filename'))

    def test_duplicate_camera_assignment_is_rejected(self):
        locations = [{'index':'0000', 'frames':[]}, {'index':'0000', 'frames':[]}]
        with self.assertRaises(ValueError):
            camera_for_depth(locations, 'depth_0000.exr', 'index')
