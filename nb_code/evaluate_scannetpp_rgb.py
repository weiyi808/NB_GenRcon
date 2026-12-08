"""Paired RGB diagnostics on fixed GT-valid scan pixels, including prediction holes."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

from nb_code.evaluate_strings_metrics import image_scores, json_scores, validate_records
from nb_code.scannetpp_pilot import verify_input
from nb_code.texture_reliability.protocol_v2 import hash_file


def safe_rgb_validity(source_mask, size):
    source_mask = np.asarray(source_mask, bool)
    if source_mask.ndim != 2 or min(size) <= 0:
        raise ValueError('Source HxW mask and positive output size required')
    height, width = source_mask.shape
    if size == (width, height):
        return source_mask.copy()
    # Pillow Lanczos has radius 3, expanded in source space for downsampling.
    rx = int(np.ceil(3*max(1., width/size[0])))+1
    ry = int(np.ceil(3*max(1., height/size[1])))+1
    safe = minimum_filter(source_mask, size=(2*ry+1, 2*rx+1), mode='nearest')
    return np.asarray(Image.fromarray(safe.astype(np.uint8)*255).resize(size, Image.Resampling.NEAREST)) > 0


def rgb_statistics(reference, prediction, valid):
    result = image_scores(reference, prediction, valid)
    return dict(gt_valid_psnr=result['common_visible_psnr'],
                gt_valid_window_ssim=result['common_visible_ssim'],
                full_psnr_diagnostic=result['full_psnr'],
                gt_valid_fraction=result['common_visible_fraction'])


def perceptual_inputs(reference, prediction, valid):
    if np.asarray(valid).shape != np.asarray(reference).shape[:2] or np.asarray(reference).shape != np.asarray(prediction).shape:
        raise ValueError('Matching RGB images and GT validity mask required')
    if not np.asarray(valid).any():
        return None, None
    return np.where(valid[..., None], reference, 0.).astype(np.float32), np.where(valid[..., None], prediction, 0.).astype(np.float32)


def evaluate(args):
    import torch
    import lpips
    if args.output.exists():
        raise FileExistsError('Choose a fresh RGB metric output directory')
    manifest = verify_input(args.input)
    split_hash = hash_file(args.input/'split_manifest.json')
    geometry = json.loads((args.geometry/'report.json').read_text())
    if geometry['inputs']['split_sha256'] != split_hash:
        raise ValueError('Geometry GT cache belongs to another split')
    source = Path(manifest['source_scene'])
    for key, path in [('gt_mesh_sha256', source/'scans/mesh_aligned_0.05.ply'),
                      ('gt_mask_sha256', source/'scans/mesh_aligned_0.05_mask.txt')]:
        if hash_file(path) != geometry['inputs'][key]:
            raise ValueError('GT scan source changed')
    roots = dict(original=args.baseline, current=args.method)
    glbs = dict(original=args.baseline_glb, current=args.method_glb)
    reports, records, artifacts = {}, {}, {}
    for label, root in roots.items():
        report = json.loads((root/'report.json').read_text())
        if report['manifest_sha256'] != split_hash or report['glb_sha256'] != hash_file(glbs[label]):
            raise ValueError('Render source identity differs')
        if not report.get('artifact_sha256'):
            raise ValueError('Render PNG hashes are mandatory')
        reports[label] = report
        records[label] = validate_records(report['records'], manifest['test_cameras'])
    model = lpips.LPIPS(net='alex').to(args.device).eval()
    rows = []
    with torch.inference_mode():
        for index, camera in enumerate(manifest['test_cameras']):
            stem = Path(camera['name']).stem
            geo_path = args.geometry/f'{stem}_geometry.npz'
            if hash_file(geo_path) != geometry['artifacts'].get(geo_path.name):
                raise ValueError('GT depth cache changed')
            with np.load(geo_path, allow_pickle=False) as data:
                valid = data['reference'] > 0
            size = (valid.shape[1], valid.shape[0])
            if manifest['heldout_mask_sha256']:
                if hash_file(camera['mask_path']) != manifest['heldout_mask_sha256'][camera['name']]:
                    raise ValueError('Source anonymization mask changed')
                with Image.open(camera['mask_path']) as mask:
                    valid &= safe_rgb_validity(np.asarray(mask.convert('L')) > 0, size)
            with Image.open(camera['image_path']) as image:
                reference_bytes = np.asarray(image.convert('RGB').resize(size, Image.Resampling.LANCZOS))
            reference = reference_bytes.astype(np.float32)/255.
            row = dict(name=camera['name'], gt_pixels=int(valid.sum()))
            predictions = {}
            for label, root in roots.items():
                if records[label][index]['size'] != list(size):
                    raise ValueError('RGB and GT cache resolutions differ')
                images = {}
                for suffix, mode in [('reference', 'RGB'), ('render', 'RGB'), ('visible', 'L')]:
                    path = root/f'{stem}_{suffix}.png'
                    h = hash_file(path)
                    if h != reports[label]['artifact_sha256'].get(path.name):
                        raise ValueError('Frozen RGB render artifact changed')
                    artifacts[str(path)] = h
                    with Image.open(path) as image:
                        if image.size != size:
                            raise ValueError('RGB artifact resolution differs')
                        images[suffix] = np.asarray(image.convert(mode))
                if not np.array_equal(images['reference'], reference_bytes):
                    raise ValueError('Saved reference differs from held-out original')
                visible = images['visible'] > 0
                if int(visible.sum()) != records[label][index]['visible_pixels']:
                    raise ValueError('Saved visibility count changed')
                prediction = images['render'].astype(np.float32)/255.
                predictions[label] = images['render']
                scores = rgb_statistics(reference, prediction, valid)
                a, b = perceptual_inputs(reference, prediction, valid)
                if a is None:
                    scores['gt_masked_lpips'] = None
                else:
                    tensors = [torch.from_numpy(x.transpose(2, 0, 1).copy())[None].to(args.device) for x in [a, b]]
                    scores['gt_masked_lpips'] = float(model(*tensors, normalize=True).item())
                scores['gt_prediction_completeness'] = float((visible & valid).sum()/valid.sum()) if valid.any() else None
                row[label] = scores
            row['different_rgb_pixels'] = int(np.any(predictions['original'] != predictions['current'], axis=-1).sum())
            rows.append(row)
            print(json.dumps(json_scores(row)), flush=True)
    keys = list(rows[0]['original'])
    means = {label:{k:float(np.mean(values)) if (values := [r[label][k] for r in rows if r[label][k] is not None]) else None for k in keys} for label in roots}
    result = dict(scope=manifest['scope'], views=len(rows),
        protocol=dict(rgb='sRGB unlit meshes; no held-out color or exposure fitting',
            validity='fixed GT scan hit and anonymization masks, conservatively eroded for source Lanczos support; NOT intersected with predicted visibility',
            psnr='mean per-view PSNR computed on GT-valid pixels, including missing prediction background',
            ssim='Gaussian 11x11 windows wholly inside GT validity',
            lpips='AlexNet v0.1, GT-invalid pixels zeroed in BOTH images, mean over views; not a masked-feature LPIPS',
            official_protocol=False, limitation='illumination/material mismatch remains; RGB diagnostics not paper depth/normal LPIPS'),
        inputs=dict(split_sha256=split_hash, geometry_report_sha256=hash_file(args.geometry/'report.json'),
            render_report_sha256={k:hash_file(root/'report.json') for k, root in roots.items()},
            glb_sha256={k:hash_file(p) for k, p in glbs.items()}, code_sha256=hash_file(__file__)),
        artifact_sha256=artifacts, means=means, per_view=rows)
    payload = json.dumps(json_scores(result), indent=2, allow_nan=False)+'\n'
    args.output.mkdir(parents=True)
    (args.output/'metrics.json').write_text(payload)
    print('Means:', json.dumps(json_scores(means)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['input', 'geometry', 'baseline', 'method', 'baseline-glb', 'method-glb', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
