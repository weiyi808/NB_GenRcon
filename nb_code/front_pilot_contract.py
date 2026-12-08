"""Frozen asset and held-out camera contracts for the synthetic pilot."""
import json
from pathlib import Path

import numpy as np

from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.protocol_v2 import hash_file


def verify_asset(source, manifest, kind, filename):
    relative = Path(filename)
    if relative.is_absolute() or '..' in relative.parts or kind not in ('render', 'scene'):
        raise ValueError('Unsafe asset identity')
    record = manifest.get('archives', {}).get(kind, {}).get('files', {}).get(filename)
    if not isinstance(record, dict) or hash_file(Path(source)/kind/relative) != record.get('sha256'):
        raise ValueError(f'Frozen raw asset changed or is unlisted: {kind}/{filename}')


def verify_prepared_input(root):
    root = Path(root)
    split = json.loads((root/'split_manifest.json').read_text())
    expected = {f'rgb/{name}' for name in split.get('train', [])}
    expected |= {'colmap/cameras.txt', 'colmap/images.txt', 'colmap/points3D.txt'}
    if set(split.get('artifacts', {})) != expected or len(split.get('train', [])) != 8:
        raise ValueError('Prepared RGB and COLMAP artifact hashes are mandatory')
    verify_artifacts(root, split)
    with (root/'colmap/points3D.txt').open() as stream:
        points = sum(bool(line.strip()) and not line.lstrip().startswith('#') for line in stream)
    if points != split.get('point_count') or points <= 0:
        raise ValueError('Frozen point count differs from prepared prior')
    return split


def verify_heldout_cameras(source, split, metadata):
    cameras = split.get('test_cameras', [])
    expected = {f'render_{index:04d}.webp' for index in [8, 9, 10]}
    if len(cameras) != 3 or {camera.get('name') for camera in cameras} != expected:
        raise ValueError('Exactly three unique held-out cameras 0008,0009,0010 required')
    locations = {camera['index']:camera for camera in metadata['locations']}
    for camera in cameras:
        index = camera['name'][7:11]
        native = locations[index]
        dimensions = {(frame['width'], frame['height']) for frame in native['frames'] if frame['type'] == 'render'}
        if len(dimensions) != 1:
            raise ValueError('Native camera resolution missing or ambiguous')
        width, height = next(iter(dimensions))
        focal = .5*width/np.tan(metadata['camera_angle_x']/2)
        expected_k = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])
        expected_pose = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(np.asarray(native['transform_matrix']))
        pose, intrinsics = np.asarray(camera.get('world_to_camera')), np.asarray(camera.get('intrinsics'))
        if ((camera.get('width'), camera.get('height')) != (width, height) or
                Path(camera.get('image_path', '')).resolve() != (Path(source)/'render'/camera['name']).resolve() or
                pose.shape != (3, 4) or intrinsics.shape != (3, 3) or
                not np.allclose(pose, expected_pose[:3], atol=1e-6, rtol=0) or
                not np.allclose(intrinsics, expected_k, atol=1e-6, rtol=0)):
            raise ValueError('Held-out calibration differs from published source metadata')
