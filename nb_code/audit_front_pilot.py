"""Check released room/camera/depth correspondence before GenRecon inference."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from nb_code.texture_reliability.protocol_v2 import hash_file


def camera_for_depth(locations, filename, association):
    match = re.fullmatch(r'depth_(\d{4})\.exr', filename)
    if match is None or association not in ('index', 'filename'):
        raise ValueError('Known depth filename and association hypothesis required')
    found = []
    for camera in locations:
        if association == 'index':
            selected = str(camera['index']) == match[1]
        else:
            selected = any(f['type'] == 'depth' and f['name'] == filename for f in camera['frames'])
        if selected:
            found.append(camera)
    if len(found) > 1:
        raise ValueError('Depth file maps to multiple camera poses')
    return found[0] if found else None


def audit(args):
    import OpenEXR
    import trimesh
    from nb_code.texture_reliability.visibility import ExactVisibility

    if args.output.exists():
        raise FileExistsError('Choose a fresh audit directory')
    if not 1 <= args.stride <= 64:
        raise ValueError('Stride must be 1..64')
    manifest = json.loads((args.source/'manifest.json').read_text())
    for kind, archive in manifest['archives'].items():
        for filename, record in archive['files'].items():
            relative = Path(filename)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe downloaded member name')
            if hash_file(args.source/kind/relative) != record['sha256']:
                raise ValueError('Downloaded asset changed')
    metadata = json.loads((args.source/'render/meta.json').read_text())
    primitives = {}
    for path in sorted((args.source/'scene').glob('*.glb')):
        loaded = trimesh.load(path, force='scene', process=False)
        for node in loaded.graph.nodes_geometry:
            transform, name = loaded.graph[node]
            mesh = loaded.geometry[name]
            glb = np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3]
            world = np.column_stack((glb[:, 0], -glb[:, 2], glb[:, 1]))
            primitives.setdefault(path.stem, []).append((world, np.asarray(mesh.faces)))
    hypotheses = {}
    for geometry in ['listed_furniture', 'all_assets']:
        vertices, faces, offset = [], [], 0
        for name, pieces in primitives.items():
            if geometry == 'listed_furniture' and name in manifest['unlisted_geometry_members']:
                continue
            for world, triangles in pieces:
                vertices.append(world)
                faces.append(triangles + offset)
                offset += len(world)
        rays = ExactVisibility(np.concatenate(vertices), np.concatenate(faces))
        for association in ['index', 'filename']:
            rows = []
            for path in sorted((args.source/'render').glob('depth_*.exr')):
                camera = camera_for_depth(metadata['locations'], path.name, association)
                if camera is None:
                    rows.append(dict(name=path.name, camera_missing=True))
                    continue
                with OpenEXR.File(str(path)) as image:
                    channels = list(image.channels().values())
                    if len(channels) != 1:
                        raise ValueError('Single depth channel or replicated RGB depth required')
                    depth = channels[0].pixels.copy()
                if depth.ndim == 3:
                    if depth.shape[2] != 3 or not np.array_equal(depth[..., 0], depth[..., 1]) or not np.array_equal(depth[..., 0], depth[..., 2]):
                        raise ValueError('EXR RGB channels are not replicated depth')
                    depth = depth[..., 0]
                height, width = depth.shape
                yy, xx = np.mgrid[0:height:args.stride, 0:width:args.stride]
                reference = depth[yy, xx].ravel()
                valid_reference = np.isfinite(reference) & (reference > 0) & (reference < 10000.)
                focal = .5*width/np.tan(metadata['camera_angle_x']/2)
                directions = np.column_stack(((xx.ravel()+.5-width/2)/focal,
                                              -(yy.ravel()+.5-height/2)/focal, -np.ones(xx.size)))
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                pose = np.asarray(camera['transform_matrix'], np.float64)
                if pose.shape != (4, 4) or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
                    raise ValueError('Rigid Blender camera pose required')
                origin = pose[:3, 3]
                world_directions = directions @ pose[:3, :3].T
                result = rays.classify(origin[None]+world_directions, origin)
                distance = result['ray_parameter']
                valid_prediction = np.isfinite(distance) & (distance > 0) & (result['first_hit_face'] >= 0)
                common = valid_reference & valid_prediction
                union = valid_reference | valid_prediction
                row = dict(name=path.name, camera_index=camera['index'],
                           reference_coverage=float(valid_reference.mean()),
                           predicted_coverage=float(valid_prediction.mean()),
                           mask_iou=float(common.sum()/union.sum()) if union.any() else None,
                           reference_hit_recall=float(common.sum()/valid_reference.sum()) if valid_reference.any() else None)
                for convention, predicted in [('ray_distance', distance), ('camera_z', distance*(-directions[:, 2]))]:
                    error = np.abs(predicted[common]-reference[common])
                    row[convention] = dict(median_absolute_error=float(np.median(error)) if len(error) else None,
                                           mean_absolute_error=float(np.mean(error)) if len(error) else None)
                rows.append(row)
            summary = dict(matched_views=sum(not row.get('camera_missing', False) for row in rows),
                           mean_mask_iou=float(np.mean([r['mask_iou'] for r in rows if r.get('mask_iou') is not None])))
            for convention in ['ray_distance', 'camera_z']:
                values = [r[convention]['median_absolute_error'] for r in rows
                          if convention in r and r[convention]['median_absolute_error'] is not None]
                summary[convention+'_mean_view_median_error'] = float(np.mean(values)) if values else None
            hypotheses[geometry+'/'+association] = dict(summary=summary, per_view=rows)
            print(geometry, association, summary, flush=True)
    report = dict(scope='publisher data correspondence audit, NOT GenRecon model metrics',
                  source_manifest_sha256=hash_file(args.source/'manifest.json'),
                  metadata_sha256=hash_file(args.source/'render/meta.json'),
                  stride=args.stride, depth_background_cutoff=10000.,
                  coordinate_hypothesis='glTF -> Blender (x,-z,y); Blender camera looks down -Z',
                  depth_units='released normalized scene units; not verified meters',
                  code_sha256=hash_file(__file__), hypotheses=hypotheses,
                  genrecon_paper_metrics_reproduced=False,
                  limitations=['Multiple input-contract hypotheses are reported, no model tuned or run',
                               'Mean over view-median depth residuals is a diagnostic, not the paper MAE',
                               'Transparent surfaces and missing architectural geometry can affect ray matching'])
    payload = json.dumps(report, indent=2, allow_nan=False)+'\n'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'report.json').write_text(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=8)
    audit(parser.parse_args())


if __name__ == '__main__':
    main()
