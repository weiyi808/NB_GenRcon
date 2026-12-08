import unittest
import subprocess
from pathlib import Path

from nb_code.prepare_reliability_datasets import aria2_command


class DownloadTests(unittest.TestCase):
    def test_launcher_help_does_not_start_download_or_compute(self):
        script = Path(__file__).resolve().parents[2]/'06_纹理可靠性诊断与多数据集测试.sh'
        result = subprocess.run(['bash',str(script),'--help'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('pilot',result.stdout)

    def test_resume_keeps_exact_partial_path_and_is_bounded(self):
        command = aria2_command('https://www.eth3d.net/data/test.7z',Path('/tmp/cache/test.part'),4,120)
        self.assertIn('--continue=true',command)
        self.assertIn('--auto-file-renaming=false',command)
        self.assertIn('--out=test.part',command)
        self.assertIn('--dir=/tmp/cache',command)
        self.assertIn('--stop=120',command)
        self.assertEqual(command[-1],'https://www.eth3d.net/data/test.7z')


if __name__ == '__main__':
    unittest.main()
