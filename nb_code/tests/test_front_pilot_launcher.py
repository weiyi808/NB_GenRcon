import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class FrontPilotLauncherTests(unittest.TestCase):
    script = Path(__file__).resolve().parents[2]/'13_GenRecon公开合成样例原版验证.sh'

    def test_help_and_preview_are_safe_and_label_the_pilot(self):
        help_result = subprocess.run(['bash', str(self.script), '--help'], capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn('不是论文复现', help_result.stdout)
        preview = subprocess.run(['bash', str(self.script), 'preview'], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn('--num_imgs_per_scene 8', preview.stdout)
        self.assertIn('baselines/genrecon_official', preview.stdout)
        self.assertNotIn('--skip_point_cleaning', preview.stdout)

    def test_run_never_overwrites_an_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory)/'keep'
            sentinel.write_text('caller')
            result = subprocess.run(['bash', str(self.script), 'run'], capture_output=True, text=True,
                                     env={**os.environ, 'OUTPUT_PATH': directory})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('拒绝覆盖', result.stderr)
            self.assertEqual(sentinel.read_text(), 'caller')
