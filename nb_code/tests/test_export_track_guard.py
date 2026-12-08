from pathlib import Path
import json
import tempfile
import unittest

from nb_code.export_track_guard_scene import export_command, verify_selection_bindings
from nb_code.texture_reliability.protocol_v2 import hash_file


class GuardExportTests(unittest.TestCase):
    def test_guard_exports_locked_sources_without_completion(self):
        command = export_command(Path('scene'), Path('guard'), 'chunk_007')
        self.assertIn('--require-all-sources', command)
        self.assertIn('nb_code.export_photo_materials', command)
        self.assertIn('guard/chunk_007/selection', command)
        self.assertNotIn('nb_code.complete_texture_support', command)

    def test_part_names_must_be_safe(self):
        for name in ('../chunk_007', 'scene', 'chunk_007/x'):
            with self.assertRaises(ValueError):
                export_command(Path('scene'), Path('guard'), name)

    def test_root_binding_rejects_valid_but_substituted_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / 'chunk_007/selection'
            selection.mkdir(parents=True)
            state = selection / 'state.npz'
            state.write_bytes(b'fixture')
            report_path = selection / 'report.json'
            report_path.write_text(json.dumps({'artifacts': {'state.npz': hash_file(state)}}))
            root_report = dict(parts={'chunk_007': {}},
                               selection_reports={'chunk_007': hash_file(report_path)})
            verify_selection_bindings(root, root_report)
            report_path.write_text(json.dumps({'scope': 'valid different run',
                                              'artifacts': {'state.npz': hash_file(state)}}))
            with self.assertRaises(ValueError):
                verify_selection_bindings(root, root_report)
            with self.assertRaises(ValueError):
                verify_selection_bindings(root, {'parts': root_report['parts']})
