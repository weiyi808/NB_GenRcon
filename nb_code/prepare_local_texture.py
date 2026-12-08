"""Freeze original local cameras for explicitly conditioning-only diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_reliability.protocol_v2 import hash_file


def local_camera_record(camera, world_to_chunk0):
    return dict(name=camera.image_path.name, image_path=str(camera.image_path.resolve()),
                camera_index=camera.index, width=camera.width, height=camera.height,
                intrinsics=(np.diag([camera.width, camera.height, 1.]) @ camera.intrinsics_norm).tolist(),
                world_to_camera=(camera.extrinsics_c0 @ world_to_chunk0).tolist())


def verify_local_manifest(manifest, scene_dir=None):
    root = Path(scene_dir or manifest.get('source_scene_dir', ''))
    if not scene_dir and not manifest.get('source_scene_dir'):
        raise ValueError('Frozen local source scene directory is required')
    required = {'scene.glb', 'cameras.json', 'chunk_transforms.json'}
    if set(manifest.get('source_sha256', {})) != required:
        raise ValueError('All frozen local geometry/calibration hashes are required')
    for name in required:
        if hash_file(root/name) != manifest['source_sha256'][name]:
            raise ValueError(f'Frozen local source changed: {name}')
    bundle = load_camera_bundle(root/'cameras.json', root/'chunk_transforms.json')
    expected = [local_camera_record(c, bundle.world_to_chunk0) for c in bundle.cameras]
    if manifest.get('input_cameras') != expected or manifest['train'] != [c['name'] for c in expected]:
        raise ValueError('Frozen input cameras differ from local source calibration')
    photos = manifest.get('input_image_sha256', {})
    if set(photos) != set(manifest['train']):
        raise ValueError('Every frozen input photo hash is required')
    for c in expected:
        if hash_file(c['image_path']) != photos[c['name']]:
            raise ValueError(f'Frozen local photo changed: {c["name"]}')


def prepare(scene_dir, output):
    scene_dir, output = Path(scene_dir).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    bundle = load_camera_bundle(scene_dir/'cameras.json', scene_dir/'chunk_transforms.json')
    cameras = [local_camera_record(c, bundle.world_to_chunk0) for c in bundle.cameras]
    if len({c['name'] for c in cameras}) != len(cameras):
        raise ValueError('Unique input image basenames required')
    manifest = dict(scope='provided local scene; conditioning views only, no independent held-out data',
                    source_scene_dir=str(scene_dir),
                    train=[c['name'] for c in cameras], test=[], test_cameras=[], input_cameras=cameras,
                    source_sha256={n:hash_file(scene_dir/n) for n in ['scene.glb', 'cameras.json', 'chunk_transforms.json']},
                    input_image_sha256={c['name']:hash_file(c['image_path']) for c in cameras},
                    geometry_prior_provenance='provided original reconstruction, not independently held out')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        stream.write(json.dumps(manifest, indent=2)+'\n')
    print(f'Frozen {len(cameras)} conditioning cameras; no held-out claim: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-manifest', type=Path)
    args = parser.parse_args()
    if args.verify_manifest:
        verify_local_manifest(json.loads(args.verify_manifest.read_text()), args.scene_dir)
        print('Verified frozen local scene and photos', flush=True)
    elif args.output:
        prepare(args.scene_dir, args.output)
    else:
        parser.error('--output or --verify-manifest required')
