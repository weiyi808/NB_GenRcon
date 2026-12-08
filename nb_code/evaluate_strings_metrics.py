"""Paired development-set metrics for frozen, unlit STRinGS GLB renders."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

from nb_code.texture_reliability.view_protocol import evaluation_cameras


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def image_scores(reference, prediction, mask):
    reference, prediction, mask = map(np.asarray, (reference, prediction, mask))
    if (reference.shape != prediction.shape or reference.ndim != 3 or
            reference.shape[-1] != 3 or mask.shape != reference.shape[:2] or
            min(mask.shape) < 11 or mask.dtype != np.bool_):
        raise ValueError('Matching RGB images and boolean HxW mask >=11 pixels required')
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1
           for a in (reference, prediction)):
        raise ValueError('Finite RGB values in [0,1] required')
    error = (reference.astype(np.float64) - prediction.astype(np.float64)) ** 2

    def psnr(mse):
        return float(-10 * np.log10(mse)) if mse > 0 else float('inf')

    score, ssim_map = structural_similarity(
        reference, prediction, data_range=1., channel_axis=-1,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
        win_size=11, full=True,
    )
    # Only score windows entirely within common visibility; never mask to black.
    safe = binary_erosion(mask, structure=np.ones((11, 11), dtype=bool))
    return dict(full_psnr=psnr(error.mean()), full_ssim=float(score),
                common_visible_psnr=psnr(error[mask].mean()) if mask.any() else None,
                common_visible_ssim=float(ssim_map[safe].mean()) if safe.any() else None,
                common_visible_fraction=float(mask.mean()),
                common_visible_ssim_fraction=float(safe.mean()))


def validate_records(records, cameras):
    if len(records) != len(cameras):
        raise ValueError('Every held-out camera must be rendered exactly once')
    by_index = {}
    for record in records:
        index = record['test_index']
        if (not isinstance(index, int) or index in by_index or
                index < 0 or index >= len(cameras) or
                record['name'] != cameras[index]['name']):
            raise ValueError('Duplicate or mismatched held-out camera')
        by_index[index] = record
    return by_index


def json_scores(value):
    if isinstance(value, dict):
        return {key:json_scores(item) for key,item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_scores(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError('NaN metric cannot be published')
        if math.isinf(value):
            return 'Infinity' if value > 0 else '-Infinity'
    return value


def evaluate(args):
    if args.output.exists():
        raise FileExistsError('Use a new metric output directory')
    manifest = json.loads(args.manifest.read_text())
    conditioning = getattr(args, 'conditioning_views', False)
    if conditioning:
        from nb_code.prepare_local_texture import verify_local_manifest
        verify_local_manifest(manifest, getattr(args, 'source_scene', None))
    cameras = evaluation_cameras(manifest, conditioning=conditioning)
    roots = dict(original=args.baseline, current=args.method)
    glbs = dict(original=args.baseline_glb, current=args.method_glb)
    reports, records, files, render_hashes = {}, {}, {}, {}
    for label, root in roots.items():
        report = json.loads((root / 'report.json').read_text())
        if report.get('view_role', 'heldout') != ('conditioning' if conditioning else 'heldout'):
            raise ValueError('Render view role differs from requested evaluation protocol')
        if (report['manifest_sha256'] != digest(args.manifest) or
                report['glb_sha256'] != digest(glbs[label])):
            raise ValueError('Render source hash differs from frozen input')
        reports[label] = digest(root / 'report.json')
        records[label] = validate_records(report['records'], cameras)
        render_hashes[label] = report.get('artifact_sha256')
        if not isinstance(render_hashes[label], dict) or not render_hashes[label]:
            raise ValueError('Render artifact hash manifest missing; render to a new directory')
    # Validate every pair before reporting any numbers.
    inputs = []
    for index, camera in enumerate(cameras):
        entry = {}
        sizes = [records[label][index]['size'] for label in roots]
        width, height = camera['width'], camera['height']
        scale = min(1., args.max_side / max(width, height))
        expected_size = [max(1, round(width * scale)), max(1, round(height * scale))]
        if sizes[0] != sizes[1] or sizes[0] != expected_size:
            raise ValueError('Render size differs from specified aspect-preserving resize')
        stem = Path(camera['name']).stem
        with Image.open(camera['image_path']) as source:
            reference = np.asarray(source.convert('RGB').resize(
                tuple(expected_size), Image.Resampling.LANCZOS))
        files[str(camera['image_path'])] = digest(camera['image_path'])
        for label, root in roots.items():
            entry[label] = {}
            for suffix, mode in [('reference', 'RGB'), ('render', 'RGB'), ('visible', 'L')]:
                path = root / f'{stem}_{suffix}.png'
                with Image.open(path) as image:
                    if list(image.size) != expected_size:
                        raise ValueError(f'Wrong image dimensions: {path}')
                    pixels = np.asarray(image.convert(mode))
                files[str(path)] = digest(path)
                if render_hashes[label].get(path.name) != files[str(path)]:
                    raise ValueError(f'Render artifact hash missing or stale: {path}')
                entry[label][suffix] = pixels
            if not np.array_equal(entry[label]['reference'], reference):
                raise ValueError('Rendered reference differs from held-out input')
            if not np.isin(entry[label]['visible'], [0, 255]).all():
                raise ValueError('Visibility mask must be binary')
            if np.count_nonzero(entry[label]['visible']) != records[label][index].get('visible_pixels'):
                raise ValueError('Render visibility count differs from frozen report')
        inputs.append((camera, reference, entry))

    import torch
    import lpips
    torch.manual_seed(0)
    model = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(args.device).eval()
    per_view = []
    with torch.inference_mode():
        for camera, reference, entry in inputs:
            ref = reference.astype(np.float32) / 255.
            ref_tensor = torch.from_numpy(ref.transpose(2, 0, 1).copy())[None].to(args.device)
            masks = {label: data['visible'] > 0 for label, data in entry.items()}
            common = masks['original'] & masks['current']
            row = dict(name=camera['name'], geometry_mask_equal=bool(
                np.array_equal(masks['original'], masks['current'])))
            row.update(original_visible_fraction=float(masks['original'].mean()),
                       current_visible_fraction=float(masks['current'].mean()),
                       lost_visible_fraction=float((masks['original'] & ~masks['current']).mean()),
                       gained_visible_fraction=float((~masks['original'] & masks['current']).mean()))
            for label, data in entry.items():
                pred = data['render'].astype(np.float32) / 255.
                scores = image_scores(ref, pred, common)
                pred_tensor = torch.from_numpy(pred.transpose(2, 0, 1).copy())[None].to(args.device)
                scores['full_lpips'] = float(model(ref_tensor, pred_tensor, normalize=True).item())
                row[label] = scores
            per_view.append(row)
            print(json.dumps(row), flush=True)
    keys = list(per_view[0]['original'])
    means = {label: {key: float(np.mean(values)) if (values := [
        row[label][key] for row in per_view if row[label][key] is not None]) else None
                    for key in keys} for label in roots}
    visibility = {key:float(np.mean([row[key] for row in per_view])) for key in
                  ['original_visible_fraction', 'current_visible_fraction',
                   'lost_visible_fraction', 'gained_visible_fraction']}
    scope = getattr(args, 'scope', None) or 'STRinGS books development; not official benchmark or independent generalization'
    if conditioning:
        scope += '; conditioning inputs only, NOT held-out quality or independent generalization'
    result = dict(scope=scope,
                  views=len(per_view), max_side=args.max_side,
                  protocol=dict(rgb='saved uint8 sRGB PNG /255; no color alignment or exposure fitting',
                                view_role='conditioning' if conditioning else 'heldout',
                                renderer='unlit full-scene, global mesh occlusion, background 0.16',
                                aggregation='arithmetic mean of per-view scores',
                                ssim='Gaussian sigma=1.5, 11x11, population covariance, RGB channel mean',
                                lpips='alex pretrained, learned v0.1, normalize=True, full image only',
                                common_visible='intersection of original/current geometry masks; not GT foreground',
                                masked_ssim='mean map over 11x11 windows wholly inside common visibility',
                                exact_match_psnr='Infinity string in JSON denotes exact equality; unavailable is null',
                                official_masks=False, official_strings_protocol=False),
                  manifest_sha256=digest(args.manifest), render_reports=reports,
                  glb_sha256={label:digest(path) for label,path in glbs.items()},
                  image_sha256=files,
                  packages={name:importlib.metadata.version(name) for name in
                            ['torch', 'torchvision', 'lpips', 'scikit-image', 'numpy', 'Pillow']},
                  means=means, visibility=visibility,
                  valid_views={label:{key:sum(row[label][key] is not None for row in per_view)
                                      for key in keys} for label in roots}, per_view=per_view)
    width, height = records['original'][0]['size']
    lines = [f'# {scope}', '',
             f'{len(per_view)} 个{"输入诊断" if conditioning else "留出"}视角，{width}x{height}，两版均采用无光照渲染，不假定几何一致。不是官方论文评测协议。', '',
             '| 方法 | 全图 PSNR ↑ | 全图 SSIM ↑ | 全图 LPIPS ↓ | 共同可见 PSNR ↑ | 共同可见 SSIM ↑ |',
             '|---|---:|---:|---:|---:|---:|']
    for label, title in [('original', '原始 GenRecon'), ('current', '当前纹理方法')]:
        metrics = means[label]
        lines.append('| ' + title + ' | ' + ' | '.join(
            f'{metrics[key]:.6f}' if metrics[key] is not None else 'N/A' for key in
            ['full_psnr', 'full_ssim', 'full_lpips', 'common_visible_psnr', 'common_visible_ssim']) + ' |')
    lines += ['', f'共同可见像素比例（逐视角均值）：{means["original"]["common_visible_fraction"]:.2%}。',
              f'模型可见比例：原始 {visibility["original_visible_fraction"]:.2%}，当前 {visibility["current_visible_fraction"]:.2%}；',
              f'全图像素中失去覆盖 {visibility["lost_visible_fraction"]:.2%}，新增覆盖 {visibility["gained_visible_fraction"]:.2%}。',
              '', '完整逐视角结果、输入哈希及版本见 metrics.json。PSNR 单位 dB。',
              '', '共同可见 mask 来自模型几何，不是真实前景标注；SSIM 仅统计完整位于 mask 内的窗口。',
              'LPIPS 只报告全图，不把特征图掩码均值冒充标准 masked LPIPS。',
              '无测试视角颜色拟合；不包含文字 CER、完整率或错误表面率，不能据此证明文字正确。',
              '若当前场景已用于方法诊断，应仅作开发集结果；单场景不能说明跨场景泛化。']
    payload = json.dumps(json_scores(result), indent=2, allow_nan=False) + '\n'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'metrics.json').write_text(payload)
    (args.output / 'README.md').write_text('\n'.join(lines) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'method', 'manifest', 'baseline-glb', 'method-glb', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--max-side', type=int, default=1024)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--scope', help='Experiment identity for JSON and Markdown; does not change scoring')
    parser.add_argument('--conditioning-views', action='store_true', help='Explicit input-view diagnostics; not independent held-out scores')
    parser.add_argument('--source-scene', type=Path, help='Frozen local source directory for conditioning diagnostics')
    args = parser.parse_args()
    if args.max_side < 11:
        raise ValueError('max-side must be >=11')
    evaluate(args)


if __name__ == '__main__':
    main()
