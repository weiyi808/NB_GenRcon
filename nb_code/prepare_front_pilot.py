"""Prepare eight synthetic input views and training-depth-only point hints."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.front_pilot_contract import verify_asset, verify_prepared_input


def cv_pose(camera_to_world):
    pose = np.asarray(camera_to_world, np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1]) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) or
            np.linalg.det(pose[:3, :3]) <= 0):
        raise ValueError('Rigid right-handed Blender camera pose required')
    return np.diag([1., -1., -1., 1.]) @ np.linalg.inv(pose)


def backproject_depth(depth, pixel_ids, intrinsics, camera_to_world):
    depth, pixel_ids, k = np.asarray(depth), np.asarray(pixel_ids), np.asarray(intrinsics)
    cv_pose(camera_to_world)
    if depth.ndim != 2 or pixel_ids.ndim != 1 or not np.issubdtype(pixel_ids.dtype, np.integer):
        raise ValueError('A depth image and integer flattened pixel indices required')
    if (pixel_ids < 0).any() or (pixel_ids >= depth.size).any() or k.shape != (3, 3):
        raise ValueError('Invalid depth sample indices or intrinsics')
    z = depth.ravel()[pixel_ids]
    if not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError('Finite positive camera-Z samples required')
    y, x = np.divmod(pixel_ids, depth.shape[1])
    points = np.column_stack(((x+.5-k[0, 2])/k[0, 0]*z,
                              -(y+.5-k[1, 2])/k[1, 1]*z, -z))
    pose = np.asarray(camera_to_world)
    return (points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def prepare(args):
    import OpenEXR
    if args.output.exists():
        raise FileExistsError('Choose a fresh pilot input directory')
    if not 1 <= args.point_count <= 100000:
        raise ValueError('Point budget must be 1..100000')
    source_manifest = json.loads((args.source/'manifest.json').read_text())
    verify_asset(args.source, source_manifest, 'render', 'meta.json')
    metadata = json.loads((args.source/'render/meta.json').read_text())
    audited = json.loads(args.audit.read_text())
    if (audited['source_manifest_sha256'] != hash_file(args.source/'manifest.json') or
            audited['metadata_sha256'] != hash_file(args.source/'render/meta.json')):
        raise ValueError('Published correspondence audit does not match source metadata')
    check = audited['hypotheses']['listed_furniture/index']['summary']
    if (check['matched_views'] != 11 or check['mean_mask_iou'] < .99 or
            check['camera_z_mean_view_median_error'] > .005):
        raise ValueError('Camera/depth correspondence audit did not pass the pilot gate')
    cameras = {c['index']:c for c in metadata['locations']}
    if len(cameras) != 11 or set(cameras) != {f'{i:04d}' for i in range(11)}:
        raise ValueError('This frozen pilot requires exactly the published eleven cameras')
    rng = np.random.default_rng(args.seed)
    points, colors, source_hashes, frames = [], [], {}, []
    dimensions = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-front-', dir=args.output.parent) as temporary:
        stage = Path(temporary)/'input'
        (stage/'rgb').mkdir(parents=True)
        (stage/'colmap').mkdir()
        for i in range(8):
            name = f'{i:04d}'
            photo_path = args.source/'render'/f'render_{name}.webp'
            depth_path = args.source/'render'/f'depth_{name}.exr'
            verify_asset(args.source, source_manifest, 'render', photo_path.name)
            verify_asset(args.source, source_manifest, 'render', depth_path.name)
            with Image.open(photo_path) as photo:
                rgb = np.asarray(photo.convert('RGB'))
            height, width = rgb.shape[:2]
            if dimensions is not None and dimensions != (width, height):
                raise ValueError('Input camera resolutions differ')
            dimensions = (width, height)
            focal = .5*width/np.tan(metadata['camera_angle_x']/2)
            k = np.array([[focal, 0, width/2], [0, focal, height/2], [0, 0, 1.]])
            with OpenEXR.File(str(depth_path)) as image:
                channel = list(image.channels().values())
                if len(channel) != 1:
                    raise ValueError('Unexpected depth EXR channels')
                depth = channel[0].pixels.copy()
            if depth.ndim == 3:
                if not np.array_equal(depth[..., 0], depth[..., 1]) or not np.array_equal(depth[..., 0], depth[..., 2]):
                    raise ValueError('Replicated depth channels required')
                depth = depth[..., 0]
            if depth.shape != rgb.shape[:2]:
                raise ValueError('Depth/RGB resolution mismatch')
            valid = np.flatnonzero(np.isfinite(depth).ravel() & (depth.ravel() > 0) & (depth.ravel() < 10000.))
            if not len(valid):
                raise ValueError('Input view has no observed depth')
            sampled = rng.choice(valid, size=min(len(valid), 20000), replace=False)
            pose = np.asarray(cameras[name]['transform_matrix'])
            points.append(backproject_depth(depth, sampled, k, pose))
            colors.append(rgb.reshape(-1, 3)[sampled])
            filename = f'render_{name}.png'
            Image.fromarray(rgb).save(stage/'rgb'/filename)
            frames.append(dict(name=filename, pose=cv_pose(pose)))
            source_hashes[name] = dict(rgb=hash_file(photo_path), depth=hash_file(depth_path))
        points, colors = np.concatenate(points), np.concatenate(colors)
        if len(points) < args.point_count:
            raise ValueError('Insufficient training depth support for requested point count')
        choose = rng.choice(len(points), size=args.point_count, replace=False)
        points, colors = points[choose], colors[choose]
        fmt = lambda array:' '.join(f'{float(value):.17g}' for value in np.asarray(array).ravel())
        width, height = dimensions
        (stage/'colmap/cameras.txt').write_text(f'1 PINHOLE {width} {height} {fmt([focal, focal, width/2, height/2])}\n')
        with (stage/'colmap/images.txt').open('w') as stream:
            for i, frame in enumerate(frames, 1):
                q = Rotation.from_matrix(frame['pose'][:3, :3]).as_quat()
                stream.write(f'{i} {fmt([q[3], *q[:3]])} {fmt(frame["pose"][:3, 3])} 1 {frame["name"]}\n\n')
        with (stage/'colmap/points3D.txt').open('w') as stream:
            for i, (point, color) in enumerate(zip(points, colors), 1):
                stream.write(f'{i} {fmt(point)} {" ".join(str(int(x)) for x in color)} 0\n')
        test_cameras = []
        for i in [8, 9, 10]:
            name = f'render_{i:04d}.webp'
            test_cameras.append(dict(name=name, image_path=str((args.source/'render'/name).resolve()),
                                     width=width, height=height, intrinsics=k.tolist(),
                                     world_to_camera=cv_pose(cameras[f'{i:04d}']['transform_matrix'])[:3].tolist()))
        split = dict(scope='public normalized synthetic pilot; NOT official GenRecon paper reproduction',
                     paper_reproduction=False, source_room=source_manifest['room_id'],
                     train=[frame['name'] for frame in frames], test=[c['name'] for c in test_cameras],
                     train_indices=list(range(8)), test_indices=[8, 9, 10],
                     test_cameras=test_cameras, point_count=len(points), seed=args.seed,
                     point_prior=f'{len(points)} samples from input-view depth only; no SfM tracks',
                     units='MIDI normalized release units, not verified meters',
                     coordinate_protocol='Blender Z-up cameras; source glTF geometry uses (x,z,-y)',
                     source_manifest_sha256=hash_file(args.source/'manifest.json'),
                     correspondence_audit_sha256=hash_file(args.audit), training_source_hashes=source_hashes,
                     limitations=['Different and unverified GenRecon paper held-out membership',
                                  'No metric-scale conversion; do not compare errors in meters',
                                  'Unlisted ceil.glb is not part of the validated depth geometry',
                                  'Held-out RGB/depth are not read by this preparation step'])
        split['artifacts'] = {str(path.relative_to(stage)):hash_file(path)
                              for folder in [stage/'rgb', stage/'colmap'] for path in folder.iterdir()}
        (stage/'split_manifest.json').write_text(json.dumps(split, indent=2)+'\n')
        verify_prepared_input(stage)
        (stage/'README.md').write_text('# GenRecon synthetic pilot input\n\nEight input RGB views, three held-out views.\n'
            'Point hints use input camera-Z depth only. No held-out RGB/depth was read.\n'
            'Normalized units and MIDI split: this is not a paper reproduction.\n')
        shutil.copytree(stage, args.output)
    print(json.dumps(dict(output=str(args.output), training_images=8, heldout_images=3, points=len(points)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'audit', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--point-count', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
