import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / '18_Blender一键打开大厅纹理.sh'


class BlenderPreviewTests(unittest.TestCase):
    def test_help_without_blender(self):
        result = subprocess.run(['bash', str(LAUNCHER), '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('BLENDER_BIN', result.stdout)

    def test_launcher_waits_and_preserves_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'scene with spaces.glb'
            model.touch()
            fake = root / 'blender'
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nsleep 0.1\nexit 7\n')
            fake.chmod(0o755)
            import os
            result = subprocess.run(
                ['bash', str(LAUNCHER), str(model)],
                env={**os.environ, 'BLENDER_BIN': str(fake), 'PREVIEW_LOG_DIR': str(root)},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertIn('--factory-startup', result.stdout)
            self.assertIn(str(model), result.stdout)
            self.assertTrue(list(root.glob('blender_preview_*.log')))

    def load_module(self):
        spec = importlib.util.spec_from_file_location('preview', ROOT / 'nb_code/blender_open_textured_scene.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_basecolor_image_not_roughness_is_activated(self):
        module = self.load_module()
        color = NS(type='TEX_IMAGE', image=object(), inputs=[], select=False)
        rough = NS(type='TEX_IMAGE', image=object(), inputs=[], select=True)
        socket = NS(links=[NS(from_node=color)])
        shader = NS(type='BSDF_PRINCIPLED', inputs={'Base Color': socket}, select=False)

        class Nodes(list):
            active = None

        nodes = Nodes([rough, color, shader])
        material = NS(use_nodes=True, node_tree=NS(nodes=nodes))
        self.assertTrue(module.activate_color_image(material))
        self.assertIs(nodes.active, color)
        self.assertFalse(rough.select)

    def test_solid_texture_settings(self):
        module = self.load_module()
        shading = NS(type='MATERIAL', color_type='MATERIAL', light='STUDIO',
                     show_shadows=True, show_cavity=True, show_specular_highlight=True,
                     show_object_outline=True)
        module.configure_shading(shading)
        self.assertEqual((shading.type, shading.color_type, shading.light), ('SOLID', 'TEXTURE', 'FLAT'))
        self.assertFalse(shading.show_shadows)
        self.assertFalse(shading.show_object_outline)

    def test_single_color_diagnostic(self):
        module = self.load_module()
        shading = NS(type='MATERIAL', color_type='TEXTURE', light='STUDIO', single_color=None)
        module.configure_shading(shading, mode='single')
        self.assertEqual(shading.color_type, 'SINGLE')
        self.assertEqual(shading.single_color, (0.65, 0.65, 0.65))

    def test_texture_option_is_forwarded(self):
        result = subprocess.run(['bash', str(LAUNCHER), '--texture', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--texture', result.stdout)

    def test_model_selector_and_mode_any_order(self):
        import os
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            launcher = Path(directory) / LAUNCHER.name
            shutil.copy2(LAUNCHER, launcher)
            scene = Path(directory) / 'output/2F-DT-part01_zup'
            native = scene / 'hall_all_observed_20261208/model/scene_photo_native.glb'
            native.parent.mkdir(parents=True)
            native.touch()
            (scene / 'scene.glb').touch()
            fake = Path(directory) / 'blender'
            fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            fake.chmod(0o755)
            for selector, mode, suffix in (
                ('--original', '--solid', '/2F-DT-part01_zup/scene.glb'),
                ('--new', '--texture', '/hall_all_observed_20261208/model/scene_photo_native.glb'),
            ):
                result = subprocess.run(
                    ['bash', str(launcher), selector, mode],
                    env={**os.environ, 'BLENDER_BIN': str(fake), 'PREVIEW_LOG_DIR': directory},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(suffix, result.stdout)
                self.assertIn('--mode\n' + ('single' if mode == '--solid' else 'texture'), result.stdout)


if __name__ == '__main__':
    unittest.main()
