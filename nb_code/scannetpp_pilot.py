"""Freeze ScanNet++ RGB inputs and aligned cameras without consuming scan GT."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_reliability.artifact_integrity import verify_artifacts


NS_TO_SCAN = np.array([[0., 1, 0, 0], [1., 0, 0, 0], [0., 0, -1, 0], [0., 0, 0, 1]])
CV_FLIP = np.diag([1., -1., -1., 1.])


def choose_inputs(frames, train, test, count=8):
    names = [Path(f['file_path']).name for f in frames]
    if (len(names) != len(set(names)) or len(train) != len(set(train)) or
            set(train) & set(test) or set(names) != set(train)):
        raise ValueError('Official training frames and disjoint split must match exactly')
    good = [f for f in frames if not f.get('is_bad', False)]
    if count < 1 or len(good) < count:
        raise ValueError('Not enough good training frames')
    return [good[i] for i in np.linspace(0, len(good)-1, count).round().astype(int)]


def camera_record(frame, metadata, source):
    c2w = np.asarray(frame['transform_matrix'], np.float64)
    if (c2w.shape != (4, 4) or not np.isfinite(c2w).all() or
            not np.allclose(c2w[3], [0, 0, 0, 1]) or
            not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-5) or
            not np.isclose(np.linalg.det(c2w[:3, :3]), 1., atol=1e-5)):
        raise ValueError('Rigid right-handed camera required')
    values = {k:frame.get(k, metadata[k]) for k in ['w', 'h', 'fl_x', 'fl_y', 'cx', 'cy']}
    if not all(np.isfinite(v) for v in values.values()) or min(values[k] for k in ['w', 'h', 'fl_x', 'fl_y']) <= 0:
        raise ValueError('Finite positive camera dimensions and focal lengths required')
    name = Path(frame['file_path']).name
    source = Path(source)
    mask = Path(frame.get('mask_path', Path(name).with_suffix('.png'))).name
    return dict(name=name, image_path=str(source/'dslr/resized_undistorted_images'/name),
                mask_path=str(source/'dslr/resized_undistorted_masks'/mask),
                width=int(values['w']), height=int(values['h']),
                intrinsics=[[values['fl_x'], 0., values['cx']], [0., values['fl_y'], values['cy']], [0., 0., 1.]],
                world_to_camera=(CV_FLIP @ np.linalg.inv(NS_TO_SCAN @ c2w)).tolist())


def verify_input(root):
    root = Path(root)
    manifest = json.loads((root/'split_manifest.json').read_text())
    expected_artifacts = {f'dslr/resized_undistorted_images/{n}' for n in manifest['train']}
    expected_artifacts |= {f'dslr/colmap/{n}' for n in ['cameras.txt', 'images.txt', 'points3D.txt']}
    expected_artifacts.add('dslr/nerfstudio/transforms_undistorted.json')
    if set(manifest['artifacts']) != expected_artifacts:
        raise ValueError('All frozen input artifacts are mandatory')
    verify_artifacts(root, manifest)
    if len(manifest['train']) != 8 or len(manifest['test']) != len(set(manifest['test'])) or set(manifest['train']) & set(manifest['test']):
        raise ValueError('Frozen 8-input disjoint split required')
    metadata = json.loads((root/'dslr/nerfstudio/transforms_undistorted.json').read_text())
    if [Path(f['file_path']).name for f in metadata['frames']] != manifest['train'] or metadata.get('test_frames'):
        raise ValueError('Model camera metadata differs from frozen input')
    source = Path(manifest['source_scene'])
    original_path = source/'dslr/nerfstudio/transforms_undistorted.json'
    split_path = source/'dslr/train_test_lists.json'
    if (hash_file(original_path) != manifest['source_metadata_sha256'] or
            hash_file(split_path) != manifest['source_split_sha256']):
        raise ValueError('Official source calibration/split changed')
    original, split = json.loads(original_path.read_text()), json.loads(split_path.read_text())
    selected = choose_inputs(original['frames'], split['train'], split['test'])
    if metadata != {**original, 'frames':selected, 'test_frames':[]}:
        raise ValueError('Staged inference calibration differs from official frozen selection')
    expected_inputs = [camera_record(f, original, source) for f in selected]
    expected_test = [camera_record(f, original, source) for f in original['test_frames']]
    if manifest['input_cameras'] != expected_inputs or manifest['test_cameras'] != expected_test:
        raise ValueError('Input or held-out camera differs from official source calibration')
    if manifest['train'] != [c['name'] for c in expected_inputs] or manifest['test'] != [c['name'] for c in expected_test]:
        raise ValueError('Frozen scene selection changed')
    if set(manifest['heldout_image_sha256']) != set(manifest['test']):
        raise ValueError('All held-out image hashes are mandatory')
    for camera in expected_test:
        if hash_file(camera['image_path']) != manifest['heldout_image_sha256'][camera['name']]:
            raise ValueError('Frozen held-out RGB changed')
    if split.get('has_masks') and set(manifest['heldout_mask_sha256']) != set(manifest['test']):
        raise ValueError('All held-out anonymization mask hashes are mandatory')
    return manifest


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    metadata_path = source/'dslr/nerfstudio/transforms_undistorted.json'
    split_path = source/'dslr/train_test_lists.json'
    metadata, split = map(lambda p:json.loads(p.read_text()), [metadata_path, split_path])
    frames = choose_inputs(metadata['frames'], split['train'], split['test'])
    heldout = metadata['test_frames']
    if {Path(f['file_path']).name for f in heldout} != set(split['test']) or len(heldout) != len(split['test']):
        raise ValueError('Official held-out cameras and split differ')
    input_cameras = [camera_record(f, metadata, source) for f in frames]
    test_cameras = [camera_record(f, metadata, source) for f in heldout]
    for camera in input_cameras+test_cameras:
        with Image.open(camera['image_path']) as image:
            if image.size != (camera['width'], camera['height']):
                raise ValueError('RGB dimensions and calibration disagree')
        if split.get('has_masks'):
            with Image.open(camera['mask_path']) as mask:
                if mask.size != (camera['width'], camera['height']):
                    raise ValueError('Anonymization mask dimensions differ')
    model_metadata = {**metadata, 'frames':frames, 'test_frames':[]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scannetpp-input-', dir=output.parent) as temp:
        stage = Path(temp)/'input'
        photos = stage/'dslr/resized_undistorted_images'
        photos.mkdir(parents=True)
        (stage/'dslr/nerfstudio').mkdir()
        artifacts = {}
        for camera in input_cameras:
            target = photos/camera['name']
            target.symlink_to(camera['image_path'])
            artifacts[str(target.relative_to(stage))] = hash_file(target)
        for filename in ['cameras.txt', 'images.txt', 'points3D.txt']:
            target = stage/'dslr/colmap'/filename
            target.parent.mkdir(exist_ok=True)
            target.symlink_to(source/'dslr/colmap'/filename)
            artifacts[str(target.relative_to(stage))] = hash_file(target)
        native = stage/'dslr/nerfstudio/transforms_undistorted.json'
        native.write_text(json.dumps(model_metadata, indent=2)+'\n')
        artifacts[str(native.relative_to(stage))] = hash_file(native)
        manifest = dict(scope='ScanNet++ single-scene controlled diagnostic, NOT verified paper reproduction',
            paper_reproduction=False, source_scene=str(source), units='meters, provided scan-aligned COLMAP frame',
            train=[c['name'] for c in input_cameras], test=[c['name'] for c in test_cameras],
            input_cameras=input_cameras, test_cameras=test_cameras,
            selection='8 rounded-linspace positions in official frame order after excluding is_bad; no GT or held-out score used',
            point_prior='provided full-scene COLMAP, including full-view reconstruction ancestry; not SfM from 8 RGB alone',
            source_metadata_sha256=hash_file(metadata_path), source_split_sha256=hash_file(split_path),
            heldout_image_sha256={c['name']:hash_file(c['image_path']) for c in test_cameras},
            heldout_mask_sha256={c['name']:hash_file(c['mask_path']) for c in test_cameras} if split.get('has_masks') else {},
            artifacts=artifacts)
        (stage/'split_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        verify_input(stage)
        stage.rename(output)
    print('Frozen 8 input /', len(test_cameras), 'held-out cameras:', output, flush=True)
    print('Inputs:', ', '.join(manifest['train']), flush=True)
    return manifest


def texture_bundle(prepared, baseline, output):
    prepared, baseline, output = Path(prepared).resolve(), Path(baseline).resolve(), Path(output).absolute()
    manifest = verify_input(prepared)
    args = json.loads((baseline/'args.json').read_text())
    if Path(args['path']).resolve() != prepared or output.exists():
        raise ValueError('Baseline input differs or output exists')
    transforms = json.loads((baseline/'chunk_transforms.json').read_text())
    chunk0 = next(c for c in transforms['chunks'] if c['index'] == 0)
    to_world = np.linalg.inv(np.asarray(chunk0['M_original_to_chunk']))
    cameras = []
    for camera in manifest['input_cameras']:
        k = np.diag([1/camera['width'], 1/camera['height'], 1.]) @ np.asarray(camera['intrinsics'])
        cameras.append(dict(img_path=camera['image_path'], intrinsics=k.tolist(),
                            extrinsics_c0=(np.asarray(camera['world_to_camera']) @ to_world).tolist()))
    actual = json.loads((baseline/'cameras.json').read_text())['scene']
    if {Path(c['img_path']).name for c in actual} != set(manifest['train']):
        raise ValueError('Actual reconstruction did not use exactly the frozen 8 inputs')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scannetpp-texture-', dir=output.parent) as temp:
        stage = Path(temp)/'bundle'
        stage.mkdir()
        for name, path in {'scene.glb':baseline/'glb_preview/scene.glb',
                           'chunk_transforms.json':baseline/'chunk_transforms.json',
                           'clean_points.ply':baseline/'clean_points.ply'}.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            (stage/name).symlink_to(path)
        (stage/'cameras.json').write_text(json.dumps(dict(scene=cameras, chunks=[]), indent=2)+'\n')
        (stage/'bundle_manifest.json').write_text(json.dumps(dict(scope=manifest['scope'],
            split_sha256=hash_file(prepared/'split_manifest.json'), scene_glb_sha256=hash_file(stage/'scene.glb'),
            baseline=str(baseline), source_camera_protocol='full original RGB with matching undistorted intrinsics'), indent=2)+'\n')
        stage.rename(output)
    print('Prepared original-resolution texture cameras:', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    texture = sub.add_parser('texture')
    texture.add_argument('--input', type=Path, required=True)
    texture.add_argument('--baseline', type=Path, required=True)
    texture.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.source, args.output)
    else:
        texture_bundle(args.input, args.baseline, args.output)


if __name__ == '__main__':
    main()
