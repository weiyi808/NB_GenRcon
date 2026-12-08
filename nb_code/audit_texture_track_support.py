"""Training-track foreground contradictions and whole-surface texture guard ablation."""
import argparse
import json
from pathlib import Path

import numpy as np

from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint
from nb_code.texture_reliability.track_guard import aggregate_track_risk, guard_surface_labels, compact_surface_ids


def guard_config(args):
    return dict(depth_rtol=args.depth_rtol, min_points=args.min_points,
                min_cameras=args.min_cameras, contradiction_fraction=args.contradiction_fraction,
                max_reprojection_error=args.max_reprojection_error)


def audit(args):
    import pycolmap
    from nb_code.finalize_texture_scene import verify_sources
    from nb_code.texture_projection.cameras import load_camera_bundle
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    from nb_code.texture_reliability.visibility import ExactVisibility

    if args.output.exists():
        raise FileExistsError('Use a fresh guard output directory')
    if not np.isfinite(args.max_reprojection_error) or args.max_reprojection_error <= 0:
        raise ValueError('Positive finite reprojection threshold required')
    # Validate all guard thresholds even if there are no usable observations.
    empty = np.empty(0, dtype=np.int64)
    config = guard_config(args)
    risk_config = {key:value for key,value in config.items() if key != 'max_reprojection_error'}
    aggregate_track_risk(empty, empty, empty, np.empty(0), 0, **risk_config)
    split = json.loads((args.prepared / 'split_manifest.json').read_text())
    model = pycolmap.Reconstruction(args.prepared / 'colmap')
    by_name = {image.name: image for image in model.images.values()}
    if set(by_name) != set(split['train']) or set(split['train']) & set(split['test']):
        raise ValueError('Only the complete training model may cast votes')
    bundle = load_camera_bundle(args.scene_dir / 'cameras.json', args.scene_dir / 'chunk_transforms.json')
    camera_names = [Path(c.image_path).name for c in bundle.cameras]
    if len(set(camera_names)) != len(camera_names) or set(camera_names) != set(by_name):
        raise ValueError('Texture camera/train image association mismatch')
    status = json.loads(args.finalization.read_text())
    if status['status'] != 'complete' or set(status['parts']) != set(status['outputs']):
        raise ValueError('Complete finalization required')
    verify_sources(args.scene_dir, args.finalization.parent, status['parts'])
    source_identity = {
        'finalization': hash_file(args.finalization),
        'scene': hash_file(args.scene_dir / 'scene.glb'),
        'split': hash_file(args.prepared / 'split_manifest.json'),
        'model': {name: hash_file(args.prepared / 'colmap' / name) for name in
                  ['cameras.txt', 'images.txt', 'points3D.txt']},
        'code': {name: hash_file(path) for name, path in
                 [('audit', Path(__file__)), ('guard', Path(__file__).parent / 'texture_reliability/track_guard.py'),
                  ('rays', Path(__file__).parent / 'texture_reliability/visibility.py')]},
    }
    scene = load_glb_scene(args.scene_dir / 'scene.glb')
    if {p.name for p in scene.parts} != set(status['parts']):
        raise ValueError('Every scene part must have a finalized selection')
    vertices = np.empty((scene.vertex_count, 3), np.float32)
    faces = np.empty((scene.face_count, 3), np.int32)
    face_surface = np.empty(scene.face_count, np.int64)
    parts, surface_offset = {}, 0
    for part in scene.parts:
        entry = status['outputs'][part.name]
        report_path = Path(entry['report'])
        source = json.loads(report_path.read_text())
        verify_artifacts(report_path.parent, source)
        if hash_file(entry['glb']) != entry['glb_sha256'] or source['glb_sha256'] != entry['glb_sha256']:
            raise ValueError('Finalized source GLB changed')
        selection = Path(source['selection'])
        parent = json.loads((selection / 'report.json').read_text())
        verify_artifacts(selection, parent)
        with np.load(selection / 'regions_and_decisions.npz', allow_pickle=False) as data:
            state = {key: data[key] for key in data.files}
        with np.load(report_path.parent / 'decisions.npz', allow_pickle=False) as data:
            if not np.array_equal(data['face_atom'], state['face_atom']) or not np.array_equal(data['camera_ids'], state['camera_ids']):
                raise ValueError('Final export atomic partition changed')
            labels = data['atom_labels'].copy()
        if ((labels != 0) & (labels != state['labels'])).any():
            raise ValueError('Export changed sources rather than only rejecting')
        local_surface, surface_keys = compact_surface_ids(state['atom_surface'])
        surface_count = len(surface_keys)
        world = glb_zup_to_original_world(np.asarray(part.vertices_world, np.float32))
        triangles = world[np.asarray(part.faces)]
        areas = .5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        start, stop = part.face_offset, part.face_offset + len(part.faces)
        vertices[part.vertex_offset:part.vertex_offset + len(world)] = world
        faces[start:stop] = np.asarray(part.faces) + part.vertex_offset
        face_surface[start:stop] = local_surface[state['face_atom']] + surface_offset
        parts[part.name] = dict(parent=parent, state=state, labels=labels, area=areas,
                                surface_offset=surface_offset, surface_count=surface_count,
                                local_surface=local_surface, surface_keys=surface_keys)
        surface_offset += surface_count
        source_identity[part.name] = dict(export_report=hash_file(report_path),
                                          selection_report=hash_file(selection / 'report.json'))
    rays = ExactVisibility(vertices, faces)
    votes = {key: [] for key in ['surface', 'point', 'camera', 'parameter']}
    cameras_report = []
    for camera in sorted(bundle.cameras, key=lambda c: c.index):
        image = by_name[Path(camera.image_path).name]
        native_camera = model.cameras[image.camera_id]
        if native_camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise ValueError('Undistorted pinhole training observations required')
        pose = camera.extrinsics_c0 @ bundle.world_to_chunk0
        intrinsics = np.diag([camera.width, camera.height, 1.]) @ camera.intrinsics_norm
        if (not np.allclose(pose[:3], image.cam_from_world().matrix(), atol=1e-6, rtol=0) or
                not np.allclose(intrinsics, native_camera.calibration_matrix(), atol=1e-6, rtol=0) or
                (camera.width, camera.height) != (native_camera.width, native_camera.height)):
            raise ValueError('Prepared model and texture camera coordinate contracts differ')
        observed = [point for point in image.points2D if point.has_point3D()]
        point_ids = np.array([point.point3D_id for point in observed], dtype=np.int64)
        xyz = np.array([model.points3D[int(key)].xyz for key in point_ids]).reshape(-1, 3)
        xy = np.array([point.xy for point in observed]).reshape(-1, 2)
        camera_xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
        projected = camera_xyz @ intrinsics.T
        projected = np.divide(projected[:, :2], projected[:, 2:], out=np.full_like(xy, np.inf),
                              where=projected[:, 2:] > 0)
        errors = np.linalg.norm(projected - xy, axis=1)
        valid = (np.isfinite(errors) & (errors <= args.max_reprojection_error) &
                 (xy[:, 0] >= 0) & (xy[:, 1] >= 0) &
                 (xy[:, 0] < camera.width) & (xy[:, 1] < camera.height))
        xyz, point_ids = xyz[valid], point_ids[valid]
        origin = np.linalg.solve(pose[:3, :3], -pose[:3, 3])
        result = rays.classify(xyz, origin)
        face = result['first_hit_face']
        surface_ids = np.full(len(face), -1, np.int64)
        surface_ids[face >= 0] = face_surface[face[face >= 0]]
        for key, value in [('surface', surface_ids), ('point', point_ids),
                           ('camera', np.full(len(face), camera.index, np.int64)),
                           ('parameter', result['ray_parameter'])]:
            votes[key].append(value)
        record = dict(camera=camera.index, observed=len(observed), accepted=int(valid.sum()),
                      first_hits=int((face >= 0).sum()),
                      early=int((result['ray_parameter'] < 1 - args.depth_rtol).sum()))
        cameras_report.append(record)
        print(json.dumps(record), flush=True)
    votes = {key: np.concatenate(value) for key, value in votes.items()}
    risk = aggregate_track_risk(votes['surface'], votes['point'], votes['camera'], votes['parameter'],
                                surface_offset, **risk_config)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'track_votes.npz', **votes, **risk)
    coverage, selection_reports = {}, {}
    for name, part in parts.items():
        state, labels = part['state'], part['labels']
        start, stop = part['surface_offset'], part['surface_offset'] + part['surface_count']
        blocked = risk['blocked'][start:stop]
        guarded = guard_surface_labels(labels, part['local_surface'], blocked)
        feasible = np.zeros_like(state['feasible'])
        feasible[:, 0] = True
        feasible[np.arange(len(guarded)), guarded] = True
        colors = state.get('atom_color_offsets', np.zeros((len(labels), 3), np.int16)).copy()
        colors[guarded == 0] = 0
        directory = args.output / name / 'selection'
        directory.mkdir(parents=True)
        np.savez_compressed(directory / 'regions_and_decisions.npz', **{
            **state, 'labels': guarded, 'feasible': feasible, 'atom_color_offsets': colors})
        selected_before, selected_after = labels[state['face_atom']] > 0, guarded[state['face_atom']] > 0
        area = part['area']
        text = state.get('is_predicted_text', np.zeros(len(labels), bool))
        coverage[name] = dict(total_area=float(area.sum()),
                              projected_area_before=float(area[selected_before].sum()),
                              projected_area_after=float(area[selected_after].sum()),
                              projected_faces_before=int(selected_before.sum()),
                              projected_faces_after=int(selected_after.sum()),
                              selected_text_atoms_before=int((text & (labels > 0)).sum()),
                              selected_text_atoms_after=int((text & (guarded > 0)).sum()),
                              blocked_surfaces=part['surface_keys'][blocked].tolist())
        report = {**part['parent'], 'fingerprint': fingerprint(dict(inputs=source_identity, config=config, part=name)),
                  'config': {**part['parent']['config'], 'source_policy': 'locked_atomic', 'track_guard': config},
                  'scope': 'training-track whole-surface guard ablation; not GT error rate',
                  'track_guard_coverage': coverage[name], 'network_training_allowed': False,
                  'artifacts': {'regions_and_decisions.npz': hash_file(directory / 'regions_and_decisions.npz')}}
        (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        selection_reports[name] = hash_file(directory / 'report.json')
    report = dict(scope='development safety ablation, not automatic promotion',
                  config={**config, 'max_reprojection_error': args.max_reprojection_error},
                  inputs=source_identity, parts=coverage, cameras=cameras_report,
                  selection_reports=selection_reports,
                  blocked_surfaces=int(risk['blocked'].sum()), total_surfaces=surface_offset,
                  network_training_allowed=False,
                  limitations=['Unknown evidence is unchanged, not certified safe',
                               'Full-view SfM ancestry remains; not train-only SfM',
                               'Surface votes are a proxy, not GT wrong-surface labels',
                               'Chunk surface identities are not merged across chunk seams',
                               'Retaining original texture cannot fix false geometry'],
                  artifacts={'track_votes.npz': hash_file(args.output / 'track_votes.npz')})
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(coverage, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['scene-dir', 'prepared', 'finalization', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--depth-rtol', type=float, default=.02)
    parser.add_argument('--min-points', type=int, default=16)
    parser.add_argument('--min-cameras', type=int, default=3)
    parser.add_argument('--contradiction-fraction', type=float, default=.8)
    parser.add_argument('--max-reprojection-error', type=float, default=2.)
    audit(parser.parse_args())


if __name__ == '__main__':
    main()
