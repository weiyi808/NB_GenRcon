import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from nb_code.fetch_front_pilot import extract_room, verify_geometry_members


def archive_bytes(entries):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        for name, contents, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == 'link':
                info.type, info.linkname = tarfile.SYMTYPE, '/tmp/escape'
                archive.addfile(info)
            else:
                info.size = len(contents)
                archive.addfile(info, io.BytesIO(contents))
    stream.seek(0)
    return stream


class FrontPilotDownloadTests(unittest.TestCase):
    def test_unlisted_assets_are_disclosed_but_missing_furniture_is_rejected(self):
        self.assertEqual(verify_geometry_members({'bed', 'room'}, {'bed'}), ['room'])
        with self.assertRaises(ValueError):
            verify_geometry_members({'room'}, {'bed'})

    def test_extracts_only_selected_room(self):
        stream = archive_bytes([('ROOT/house/other/no.txt', b'other', 'file'),
                                ('ROOT/house/room/model.glb', b'model', 'file'),
                                ('ROOT/house/room/sub/camera.json', b'{}', 'file'),
                                ('ROOT/next/room/end.txt', b'end', 'file')])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'output'
            result = extract_room(stream, output, 'ROOT', 'house/room')
            self.assertEqual(set(result['files']), {'model.glb', 'sub/camera.json'})
            self.assertEqual((output/'model.glb').read_bytes(), b'model')
            self.assertFalse((output/'no.txt').exists())
            self.assertTrue(result['reached_next_house'])

    def test_refuses_traversal_links_and_oversized_members(self):
        for name, kind, limit in [('ROOT/house/room/../../bad', 'file', 100),
                                  ('ROOT/house/room/link', 'link', 100),
                                  ('ROOT/house/room/big', 'file', 2)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    extract_room(archive_bytes([(name, b'1234', kind)]), Path(directory)/'out',
                                 'ROOT', 'house/room', max_member_bytes=limit)

    def test_missing_room_cannot_be_published_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                extract_room(archive_bytes([('ROOT/house/other/a', b'x', 'file')]),
                             Path(directory)/'out', 'ROOT', 'house/room')

    def test_pax_metadata_is_included_in_decompression_budget(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w:gz', format=tarfile.PAX_FORMAT) as archive:
            member = tarfile.TarInfo('ROOT/house/room/a')
            member.size = 1
            member.pax_headers = {'comment':'x'*(2*1024**2)}
            archive.addfile(member, io.BytesIO(b'x'))
        stream.seek(0)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, '[Dd]ecompressed'):
                extract_room(stream, Path(directory)/'out', 'ROOT', 'house/room', max_scan_bytes=1024)
