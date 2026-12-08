import tempfile
from pathlib import Path
import unittest

from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.protocol_v2 import hash_file


class ArtifactIntegrityTests(unittest.TestCase):
    def test_declared_file_digest_and_manifest_field_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'evidence.npz'
            path.write_bytes(b'original')
            record = {'files':{path.name:hash_file(path)}}
            verify_artifacts(root,record,'files')
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify_artifacts(root,record,'files')

    def test_missing_and_outside_artifacts_are_not_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            for manifest in ({'artifacts':{}},{'artifacts':{'missing':'digest'}},{'artifacts':{'../outside':'digest'}}):
                with self.assertRaises(ValueError):
                    verify_artifacts(Path(directory),manifest)
