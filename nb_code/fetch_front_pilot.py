"""Fetch one public MIDI 3D-FRONT room, not the GenRecon paper benchmark."""
import argparse
import hashlib
import gzip
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

import requests


REPOSITORY = 'huanngzh/3D-Front'
REVISION = '156fc5312ea613d4e92cbf5da1fddfa61bbad3b2'
ROOM = 'fe6717d3-31e0-41a2-83e6-98c29c3461df/SecondBedroom-1656'


def verify_geometry_members(actual, expected):
    missing = set(expected) - set(actual)
    if missing:
        raise ValueError(f'Extracted geometry is missing listed furniture: {sorted(missing)}')
    return sorted(set(actual) - set(expected))


def extract_room(stream, output, archive_root, room_id, max_member_bytes=256*1024**2,
                 max_output_bytes=1024**3, max_scan_bytes=2*1024**3):
    room = PurePosixPath(room_id)
    if room.is_absolute() or len(room.parts) != 2 or '..' in room.parts:
        raise ValueError('A house/room identifier is required')
    prefix = (archive_root, *room.parts)
    files, scanned, written, reached_next = {}, 0, 0, False
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with gzip.GzipFile(fileobj=stream, mode='rb') as decoded, tarfile.open(
            fileobj=PrefixReader(decoded, max_scan_bytes, label='Decompressed archive stream'), mode='r|') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or '..' in name.parts:
                raise ValueError('Unsafe archive path')
            parts = name.parts
            if files and len(parts) >= 2 and parts[0] == archive_root and parts[1] != room.parts[0]:
                reached_next = True
                break
            scanned += member.size
            if scanned > max_scan_bytes:
                raise ValueError('Archive scan exceeds decompressed byte budget')
            if parts[:3] != prefix or member.isdir():
                continue
            if not member.isfile() or len(parts) <= 3 or member.size > max_member_bytes:
                raise ValueError('Only bounded regular files may be extracted')
            relative = PurePosixPath(*parts[3:])
            if str(relative) in files:
                raise ValueError('Duplicate archive member')
            written += member.size
            if written > max_output_bytes:
                raise ValueError('Selected room exceeds output byte budget')
            target = output.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, count = hashlib.sha256(), 0
            with archive.extractfile(member) as source, target.open('xb') as destination:
                for block in iter(lambda: source.read(1024*1024), b''):
                    count += len(block)
                    destination.write(block)
                    digest.update(block)
            if count != member.size:
                raise ValueError('Truncated archive member')
            files[str(relative)] = dict(bytes=count, sha256=digest.hexdigest())
    if not files:
        raise ValueError('Selected room not found')
    return dict(files=files, output_bytes=written, scanned_bytes=scanned,
                reached_next_house=reached_next,
                complete_archive_checksum_verified=False)


class PrefixReader:
    def __init__(self, stream, limit, label='Compressed archive prefix'):
        self.stream, self.limit, self.count, self.label = stream, limit, 0, label

    def read(self, size=-1):
        remaining = self.limit - self.count
        if remaining <= 0:
            raise ValueError(f'{self.label} budget exceeded')
        block = self.stream.read(min(remaining, size if size >= 0 else remaining))
        self.count += len(block)
        return block


def fetch(args):
    if args.output.exists():
        raise FileExistsError('Choose a new pilot output directory')
    if not 1 <= args.prefix_mib <= 512:
        raise ValueError('Archive prefix budget must be 1..512 MiB')
    endpoint = args.endpoint.rstrip('/')
    info = requests.get(f'{endpoint}/api/datasets/{REPOSITORY}', timeout=20)
    info.raise_for_status()
    metadata = info.json()
    if metadata['sha'] != REVISION or metadata.get('gated'):
        raise ValueError('Pinned public release metadata changed; audit before downloading')
    if metadata.get('cardData', {}).get('license') != 'cc-by-nc-4.0':
        raise ValueError('Unexpected dataset license')
    base = f'{endpoint}/datasets/{REPOSITORY}/resolve/{REVISION}/'
    reference = {}
    for filename in ['midi_test_room_ids.json', 'midi_test_furniture_ids.json']:
        response = requests.get(base+filename, timeout=20)
        response.raise_for_status()
        reference[filename] = response.json()
    rooms = reference['midi_test_room_ids.json']
    if ROOM not in rooms:
        raise ValueError('Preselected archive room is not in the released MIDI test list')
    expected_objects = set(reference['midi_test_furniture_ids.json'][rooms.index(ROOM)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.front-pilot-', dir=args.output.parent) as temporary:
        stage = Path(temporary)/'room'
        stage.mkdir()
        for filename, contents in reference.items():
            (stage/filename).write_text(json.dumps(contents, indent=2)+'\n')
        reports = {}
        for kind, archive_name in [('scene', '3D-FRONT-TEST-SCENE'), ('render', '3D-FRONT-TEST-RENDER')]:
            budget = args.prefix_mib*1024**2
            # The query separates bounded prefix requests from proxy-cached ranges.
            url = base+archive_name+'.tar.gz'+f'?download=1&prefix_bytes={budget}'
            print(f'Fetching bounded {kind} prefix for {ROOM}', flush=True)
            with requests.get(url, headers={'Range':f'bytes=0-{budget-1}', 'Accept-Encoding':'identity'},
                              stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith('bytes 0-'):
                    raise ValueError('Server must honor a zero-based bounded range')
                reader = PrefixReader(response.raw, budget)
                report = extract_room(reader, stage/kind, archive_name, ROOM)
                report.update(compressed_bytes_read=reader.count,
                              content_range=response.headers.get('Content-Range'),
                              source_url=base+archive_name+'.tar.gz')
                reports[kind] = report
            print(f'{kind}: {len(report["files"])} files, {report["output_bytes"]} extracted bytes', flush=True)
        actual_objects = {Path(name).stem for name in reports['scene']['files'] if name.endswith('.glb')}
        extra_geometry = verify_geometry_members(actual_objects, expected_objects)
        result = dict(scope='public synthetic pipeline pilot; NOT confirmed GenRecon evaluation scene',
                      repository=REPOSITORY, revision=REVISION, license='CC-BY-NC-4.0',
                      room_id=ROOM, selection='first geometry archive room, chosen before model/render metrics',
                      midi_test_membership_verified=True, expected_object_count=len(expected_objects),
                      unlisted_geometry_members=extra_geometry,
                      genrecon_paper_test_membership_verified=False,
                      genrecon_paper_metrics_reproduced=False, genrecon_input_prepared=False,
                      archives=reports,
                      limitations=['This is the MIDI test split, not verified GenRecon held-out membership',
                                   'Full archive checksum is not verified for a bounded-prefix extraction',
                                   'Image/camera/mesh coordinate consistency must be audited before inference',
                                   'Whether architectural room geometry is present is not yet verified'])
        (stage/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')
        (stage/'README.md').write_text(
            '# Public 3D-FRONT pipeline pilot\n\n'
            'One room from the public MIDI release, CC-BY-NC-4.0.\n'
            'This is NOT a confirmed GenRecon paper evaluation scene or a reproduced result.\n'
            'Raw meshes, renders and source membership are frozen in manifest.json.\n'
            'Audit cameras, material coordinates and room architecture before inference.\n')
        shutil.copytree(stage, args.output)
    print(json.dumps(dict(output=str(args.output), room_id=ROOM, objects=len(expected_objects)), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='https://hf-mirror.com')
    parser.add_argument('--prefix-mib', type=int, default=128)
    fetch(parser.parse_args())


if __name__ == '__main__':
    main()
