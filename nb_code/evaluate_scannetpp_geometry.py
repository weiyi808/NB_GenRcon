"""Metric-scale held-out depth/flat-normal diagnostics; not the paper evaluation harness."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from nb_code.scannetpp_pilot import verify_input
from nb_code.texture_reliability.protocol_v2 import hash_file


def depth_metrics(reference, prediction, valid_mask=None):
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    if reference.shape != prediction.shape:
        raise ValueError('Matching depth shapes required')
    valid = np.isfinite(reference) & (reference > 0)
    if valid_mask is not None:
        if np.asarray(valid_mask).shape != valid.shape:
            raise ValueError('Matching validity mask required')
        valid &= np.asarray(valid_mask, bool)
    common = valid & np.isfinite(prediction) & (prediction > 0)
    delta = prediction[common].astype(np.float64)-reference[common].astype(np.float64)
    truth = reference[common].astype(np.float64)
    return dict(mae_m=float(np.abs(delta).mean()) if len(delta) else None,
                rmse_m=float(np.sqrt(np.square(delta).mean())) if len(delta) else None,
                absrel=float((np.abs(delta)/truth).mean()) if len(delta) else None,
                sqrel=float((np.square(delta)/truth).mean()) if len(delta) else None,
                completeness=float(common.sum()/valid.sum()) if valid.any() else None,
                gt_pixels=int(valid.sum()), common_pixels=int(common.sum()))


def normal_angles(reference, prediction):
    a, b = np.asarray(reference, np.float64), np.asarray(prediction, np.float64)
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError('Matching normal vectors required')
    lengths = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (lengths <= 0).any():
        raise ValueError('Finite nonzero normals required')
    return np.degrees(np.arccos(np.clip(np.sum(a*b, axis=-1)/lengths, -1., 1.)))


def camera_rays(camera, max_side):
    w, h = camera['width'], camera['height']
    scale = min(1., max_side/max(w, h))
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    k = np.diag([width/w, height/h, 1.]) @ np.asarray(camera['intrinsics'])
    yy, xx = np.mgrid[:height, :width]
    dc = np.column_stack(((xx.ravel()+.5-k[0, 2])/k[0, 0],
                          (yy.ravel()+.5-k[1, 2])/k[1, 1], np.ones(xx.size)))
    pose = np.asarray(camera['world_to_camera'])
    origin = -pose[:3, :3].T @ pose[:3, 3]
    dw = dc @ pose[:3, :3]
    length = np.linalg.norm(dw, axis=1)
    return origin, dw/length[:, None], 1/length, (width, height)


def trace_maps(rays, origin, directions, z_factor, size, forbidden_faces=None):
    hit = rays.classify(origin[None]+directions, origin)
    ids = hit['first_hit_face']
    valid = (ids >= 0) & np.isfinite(hit['ray_parameter']) & (hit['ray_parameter'] > 0)
    if forbidden_faces is not None:
        valid &= ~forbidden_faces[ids.clip(min=0)]
    depth = np.zeros(len(ids), np.float32)
    normals = np.zeros((len(ids), 3), np.float32)
    depth[valid] = (hit['ray_parameter'][valid]*z_factor[valid]).astype(np.float32)
    normals[valid] = rays.mesh.face_normals[ids[valid]]
    flip = np.einsum('ij,ij->i', normals, directions) > 0
    normals[flip] *= -1
    return depth.reshape(size[1], size[0]), normals.reshape(size[1], size[0], 3)


def evaluate(args):
    import trimesh
    from nb_code.texture_reliability.visibility import ExactVisibility
    if args.output.exists():
        raise FileExistsError('Choose a fresh evaluation directory')
    manifest = verify_input(args.input)
    source = Path(manifest['source_scene'])
    gt_path, mask_path = source/'scans/mesh_aligned_0.05.ply', source/'scans/mesh_aligned_0.05_mask.txt'
    gt = trimesh.load(gt_path, force='mesh', process=False)
    predicted = trimesh.load(args.mesh, force='mesh', process=False)
    gt_rays = ExactVisibility(gt.vertices, gt.faces)
    pred_rays = ExactVisibility(predicted.vertices, predicted.faces)
    forbidden_vertices = np.zeros(len(gt.vertices), bool)
    ids = np.loadtxt(mask_path, dtype=np.int64, ndmin=1)
    if ids.size and ((ids < 0).any() or (ids >= len(gt.vertices)).any()):
        raise ValueError('GT anonymization indices outside vertex range')
    forbidden_vertices[ids] = True
    forbidden_faces = forbidden_vertices[np.asarray(gt.faces)].any(1)
    rows = []
    totals = dict(gt=0, common=0, absolute=0., square=0., absrel=0., sqrel=0., angle=0.)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scannetpp-eval-', dir=args.output.parent) as temp:
        stage = Path(temp)/'results'
        stage.mkdir()
        for camera in manifest['test_cameras']:
            origin, directions, z_factor, size = camera_rays(camera, args.max_side)
            reference, normal_gt = trace_maps(gt_rays, origin, directions, z_factor, size, forbidden_faces)
            prediction, normal_pred = trace_maps(pred_rays, origin, directions, z_factor, size)
            if manifest['heldout_mask_sha256']:
                if hash_file(camera['mask_path']) != manifest['heldout_mask_sha256'][camera['name']]:
                    raise ValueError('Frozen anonymization mask changed')
                with Image.open(camera['mask_path']) as mask:
                    allowed = np.asarray(mask.convert('L').resize(size, Image.Resampling.NEAREST)) > 0
                reference[~allowed] = 0
            common = (reference > 0) & (prediction > 0)
            score = depth_metrics(reference, prediction)
            angles = normal_angles(normal_gt[common], normal_pred[common]) if common.any() else np.array([])
            row = dict(name=camera['name'], **score,
                       normal_angular_error_deg=float(angles.mean()) if angles.size else None)
            rows.append(row)
            delta = prediction[common].astype(np.float64)-reference[common]
            truth = reference[common].astype(np.float64)
            totals['gt'] += score['gt_pixels']
            totals['common'] += score['common_pixels']
            totals['absolute'] += float(np.abs(delta).sum())
            totals['square'] += float(np.square(delta).sum())
            totals['absrel'] += float((np.abs(delta)/truth).sum())
            totals['sqrel'] += float((np.square(delta)/truth).sum())
            totals['angle'] += float(angles.sum())
            name = Path(camera['name']).stem
            np.savez_compressed(stage/f'{name}_geometry.npz', reference=reference, prediction=prediction,
                                reference_normals=normal_gt.astype(np.float16), prediction_normals=normal_pred.astype(np.float16))
            upper = max(float(np.quantile(reference[reference > 0], .99)), 1e-6) if (reference > 0).any() else 1.
            panels = [Image.fromarray(np.rint(np.clip(d/upper, 0, 1)*255).astype(np.uint8)).convert('RGB') for d in [reference, prediction]]
            sheet = Image.new('RGB', (2*size[0], size[1]+24), 'white')
            for i, panel in enumerate(panels):
                sheet.paste(panel, (i*size[0], 24))
            draw = ImageDraw.Draw(sheet)
            draw.text((4, 5), 'Scan GT depth', fill='black')
            draw.text((size[0]+4, 5), 'original GenRecon depth', fill='black')
            sheet.save(stage/f'{name}_depth_comparison.png')
            print(json.dumps(row), flush=True)
        n = totals['common']
        pooled = dict(mae_m=totals['absolute']/n if n else None,
            rmse_m=float(np.sqrt(totals['square']/n)) if n else None,
            absrel=totals['absrel']/n if n else None, sqrel=totals['sqrel']/n if n else None,
            completeness=n/totals['gt'] if totals['gt'] else None,
            normal_angular_error_deg=totals['angle']/n if n else None, gt_pixels=totals['gt'], common_pixels=n)
        report = dict(scope=manifest['scope'], paper_reproduction=False, units='meters', views=len(rows),
            protocol=dict(max_side=args.max_side, pixel_center_rays=True, aggregation='pooled common-valid pixels across all held-out frames',
                normals='flat triangle normals, oriented toward camera; diagnostic, not verified author rendering',
                masks='GT first-hit faces incident to anonymized vertices invalid; image anonymization masks invalid',
                missing_predictions='excluded from depth/normal errors, separately penalized in completeness',
                alignment='fixed provided COLMAP scan frame; no prediction-to-GT fitting'),
            inputs=dict(mesh_sha256=hash_file(args.mesh), gt_mesh_sha256=hash_file(gt_path),
                gt_mask_sha256=hash_file(mask_path), split_sha256=hash_file(args.input/'split_manifest.json'), code_sha256=hash_file(__file__)),
            predicted_faces=len(predicted.faces), gt_faces=len(gt.faces), pooled=pooled, per_view=rows,
            limitations=['Single scene not confirmed in paper 25-scene set', 'Full-view COLMAP ancestry remains',
                'No official observation-envelope 3D evaluation or CLIP scores', 'Normal rendering and masks not verified against author harness'])
        report['artifacts'] = {p.name:hash_file(p) for p in stage.iterdir()}
        (stage/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        stage.rename(args.output)
    print('Pooled:', json.dumps(pooled), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['input', 'mesh', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--max-side', type=int, default=876)
    args = parser.parse_args()
    if not 32 <= args.max_side <= 1752:
        parser.error('max-side must be 32..1752')
    evaluate(args)


if __name__ == '__main__':
    main()
