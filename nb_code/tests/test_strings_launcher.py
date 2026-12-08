import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class StringsLauncherTests(unittest.TestCase):
    script = Path(__file__).resolve().parents[2] / '12_STRinGS完整场景重建.sh'

    def test_help_does_not_require_python_or_start_compute(self):
        env = dict(os.environ, GENRECON_PYTHON='/not/installed/python')
        result = subprocess.run(['bash', str(self.script), '--help'], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('NUM_IMGS_PER_SCENE', result.stdout)

    def test_preview_has_explicit_smoke_budget_and_training_input(self):
        env = dict(os.environ, GENRECON_PYTHON='/not/installed/python')
        result = subprocess.run(['bash', str(self.script), 'preview'], env=env,
                                cwd='/tmp', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('strings360_books_train_zup', result.stdout)
        self.assertIn('--num_imgs_per_scene 32', result.stdout)
        self.assertIn('genrecon_smoke', result.stdout)

    def test_preview_allows_separate_full_budget_output(self):
        env = dict(os.environ, NUM_IMGS_PER_SCENE='999', OUTPUT_PATH='/tmp/full-run')
        result = subprocess.run(['bash', str(self.script), 'preview'], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--num_imgs_per_scene 999', result.stdout)
        self.assertIn('/tmp/full-run', result.stdout)

    def test_glb_refuses_completed_export(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d)
            (output / 'scene.glb').write_bytes(b'existing')
            env = dict(os.environ, GENRECON_PYTHON='/usr/bin/echo', OUTPUT_PATH=d)
            result = subprocess.run(['bash', str(self.script), 'glb'], env=env,
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('拒绝覆盖', result.stderr)
            self.assertEqual((output / 'scene.glb').read_bytes(), b'existing')

    def test_preview_glb_has_separate_directory_and_explicit_budget(self):
        env = dict(os.environ, GENRECON_PYTHON='/usr/bin/echo', OUTPUT_PATH='/tmp/input-run')
        result = subprocess.run(['bash', str(self.script), 'preview-glb'], env=env,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('/tmp/input-run/glb_preview', result.stdout)
        self.assertIn('--texture_size 2048', result.stdout)
        self.assertIn('--simplify_threshold 100000', result.stdout)
        self.assertIn('--skip_remesh', result.stdout)

    def test_glb_requires_artifact_even_when_exporter_returns_zero(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, GENRECON_PYTHON='/usr/bin/true', OUTPUT_PATH=d)
            result = subprocess.run(['bash', str(self.script), 'glb'], env=env,
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('未生成', result.stderr)


if __name__ == '__main__':
    unittest.main()
