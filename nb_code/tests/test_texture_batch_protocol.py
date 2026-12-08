import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from nb_code.optimize_texture_batch import main


class BatchProtocolTests(unittest.TestCase):
    def test_collect_forwards_explicit_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'chunk_transforms.json').write_text(json.dumps({'chunks': [{'index': 0}]}))
            calls = []
            def execute(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=0)
            argv = ['batch', '--scene-dir', str(root), '--detections', str(root/'detections.json'),
                    '--output-root', str(root/'outputs'), '--parts', 'chunk_000', '--stage', 'collect',
                    '--protocol', str(root/'protocol.json')]
            with patch.object(sys, 'argv', argv), patch.object(subprocess, 'run', execute):
                main()
            self.assertEqual(len(calls), 1)
            command = calls[0]
            self.assertEqual(command[command.index('--protocol')+1], str(root/'protocol.json'))


if __name__ == '__main__':
    unittest.main()
