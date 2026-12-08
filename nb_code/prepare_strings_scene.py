"""Prepare training-only COLMAP text inputs for GenRecon's Iphone mode.

The official full-view SfM geometry is shared, not re-estimated on training
images. Test RGB is excluded, including when computing sparse point colors.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import pycolmap


def split_views(names, hold=8):
    names = sorted(names)
    if hold < 2 or len(names) != len(set(names)):
        raise ValueError('hold must be >=2 and image names must be unique')
    train = [name for i, name in enumerate(names) if i % hold]
    test = names[::hold]
    if not train or not test:
        raise ValueError('Both training and test views are required')
    return train, test


def _numbers(values):
    return ' '.join(format(float(v), '.17g') for v in values)


def prepare_scene(source, output, hold=8, align_camera_up=False):
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing output: {output}')
    reconstruction = pycolmap.Reconstruction(source / 'sparse' / '0')
    images = {image.name: image for image in reconstruction.images.values()}
    train, test = split_views([i.name for i in reconstruction.images.values()], hold)
    train_ids = {images[name].image_id for name in train}
    world_from_source = np.eye(4)
    if align_camera_up:
        from scipy.spatial.transform import Rotation

        up = np.mean([-images[name].cam_from_world().rotation.matrix().T[:, 1]
                      for name in train], axis=0)
        if np.linalg.norm(up) < 0.7:
            raise ValueError('Training camera up vectors are not sufficiently consistent')
        world_from_source[:3, :3] = Rotation.align_vectors(
            [[0, 0, 1]], [up / np.linalg.norm(up)]
        )[0].as_matrix()

    def transformed_pose(image):
        matrix = image.cam_from_world().matrix().copy()
        matrix[:, :3] = matrix[:, :3] @ world_from_source[:3, :3].T
        return matrix
    for name, image in images.items():
        if Path(name).name != name or any(c.isspace() for c in name):
            raise ValueError('This adapter requires flat, whitespace-free image names')
        if not (source / 'images' / name).is_file():
            raise FileNotFoundError(source / 'images' / name)
        camera = reconstruction.cameras[image.camera_id]
        if camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise ValueError(f'Undistort {camera.model_name} before preparation')
        if not np.isfinite(image.cam_from_world().matrix()).all():
            raise ValueError(f'Invalid pose: {name}')
    valid_observations = {}
    excluded = 0
    for name in train:
        image = images[name]
        camera = reconstruction.cameras[image.camera_id]
        xy = np.asarray([p.xy for p in image.points2D]).reshape(-1, 2)
        valid = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (
            xy < [camera.width, camera.height]
        ).all(1)
        excluded += sum(not valid[j] and p.has_point3D()
                        for j, p in enumerate(image.points2D))
        valid_observations[image.image_id] = valid

    def valid_track(element):
        return (element.image_id in train_ids
                and valid_observations[element.image_id][element.point2D_idx])

    point_ids = sorted(
        key for key, p in reconstruction.points3D.items()
        if np.isfinite(p.xyz).all()
        and len({e.image_id for e in p.track.elements if valid_track(e)}) >= 2
    )
    if not point_ids:
        raise ValueError('No finite sparse points with two training observations')
    row = {key: i for i, key in enumerate(point_ids)}
    sums = np.zeros((len(row), 3), dtype=np.float64)
    counts = np.zeros(len(row), dtype=np.int64)
    for name in train:
        image = images[name]
        camera = reconstruction.cameras[image.camera_id]
        with Image.open(source / 'images' / name) as photo:
            if photo.size != (camera.width, camera.height):
                raise ValueError(f'Image/calibration dimensions differ: {name}')
            rgb = np.asarray(photo.convert('RGB'))
        samples = [(row[p.point3D_id], p.xy) for j, p in enumerate(image.points2D)
                   if p.point3D_id in row and valid_observations[image.image_id][j]]
        if samples:
            indices = np.array([s[0] for s in samples])
            xy = np.array([s[1] for s in samples])
            pixels = np.floor(xy).astype(np.int64)
            np.add.at(sums, indices, rgb[pixels[:, 1], pixels[:, 0]])
            np.add.at(counts, indices, 1)
    if (counts < 2).any():
        raise ValueError('Inconsistent training point tracks')
    colors = np.rint(sums / counts[:, None]).astype(np.uint8)
    test_cameras = []
    for name in test:
        image = images[name]
        camera = reconstruction.cameras[image.camera_id]
        test_cameras.append(dict(
            name=name, image_path=str(source / 'images' / name),
            width=camera.width, height=camera.height,
            intrinsics=camera.calibration_matrix().tolist(),
            world_to_camera=transformed_pose(image).tolist(),
        ))
    model = source / 'sparse' / '0'
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(model.iterdir())
              if p.is_file() and p.suffix in ('.bin', '.txt')}
    manifest = dict(
        source=str(source), output=str(output), train=train, test=test,
        split_rule=f'lexicographic filename order; zero-based index % {hold} == 0 is test',
        source_model_sha256=hashes, point_count=len(point_ids),
        point_color_source='training_observations_only',
        point_color_sampling='floor of registered 2D feature; mean RGB across training observations',
        excluded_training_observations=int(excluded),
        sfm_protocol='official full-view SfM; training tracks filtered; NOT train-only SfM',
        coordinate_protocol=('training-camera-up aligned to +Z; arbitrary SfM scale'
                             if align_camera_up else 'unaltered COLMAP world coordinates; arbitrary SfM scale'),
        world_from_source=world_from_source.tolist(),
        test_cameras=test_cameras,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.strings-prepare-', dir=output.parent) as temp:
        prepared = Path(temp) / 'scene'
        colmap = prepared / 'colmap'
        colmap.mkdir(parents=True)
        (prepared / 'rgb').mkdir()
        camera_ids = sorted({images[name].camera_id for name in train})
        with (colmap / 'cameras.txt').open('w') as stream:
            for key in camera_ids:
                c = reconstruction.cameras[key]
                stream.write(f'{key} {c.model_name} {c.width} {c.height} {_numbers(c.params)}\n')
        with (colmap / 'images.txt').open('w') as stream:
            for name in train:
                image = images[name]
                pose = transformed_pose(image)
                q = pycolmap.Rotation3d(pose[:, :3]).quat
                stream.write(f'{image.image_id} {_numbers([q[3], *q[:3]])} '
                             f'{_numbers(pose[:, 3])} {image.camera_id} {name}\n')
                stream.write(' '.join(
                    f'{_numbers(p.xy)} '
                    f'{p.point3D_id if p.point3D_id in row and valid_observations[image.image_id][j] else -1}'
                    for j, p in enumerate(image.points2D)) + '\n')
                (prepared / 'rgb' / name).symlink_to(source / 'images' / name)
        with (colmap / 'points3D.txt').open('w') as stream:
            for key in point_ids:
                p = reconstruction.points3D[key]
                rgb = ' '.join(str(int(c)) for c in colors[row[key]])
                track = ' '.join(f'{e.image_id} {e.point2D_idx}' for e in p.track.elements
                                 if valid_track(e))
                xyz = world_from_source[:3, :3] @ p.xyz
                stream.write(f'{key} {_numbers(xyz)} {rgb} {p.error:.17g} {track}\n')
        (prepared / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        prepared.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hold', type=int, default=8)
    parser.add_argument('--align-camera-up', action='store_true',
                        help='Align mean training-camera up to +Z; retain inverse via manifest')
    args = parser.parse_args()
    result = prepare_scene(args.source, args.output, args.hold, args.align_camera_up)
    print(json.dumps({k: result[k] for k in ['output', 'point_count', 'sfm_protocol']}))
    print(f"train={len(result['train'])}, test={len(result['test'])}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
