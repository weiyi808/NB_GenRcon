import unittest
import numpy as np

from nb_code.audit_texture_rendering import check_isolation_scope


class AuditScopeTests(unittest.TestCase):
    def test_zero_offset_original_scope_remains_supported(self):
        check_isolation_scope({'surface_color_offsets':{'26':[[0,0,0]]}}, {})

    def test_color_transforms_cannot_be_reported_as_uv_errors(self):
        cases = [({'surface_color_offsets':{'26':[[1,0,0]]}},{}),
            ({},{'atom_color_offsets':np.array([[0,4,0]])}),({'parent':'native-parent'},{})]
        for report,state in cases:
            with self.assertRaises(ValueError):
                check_isolation_scope(report,state)
