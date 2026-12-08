"""Probe pose sensitivity on official real-image COLMAP tracks, without mesh claims."""
import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
import pycolmap
from PIL import Image

from nb_code.texture_reliability.geometry import project, perturb, normalize_text_pose
from nb_code.texture_reliability.real_tracks import partition_views, compare_candidates


def run_scene(root, model, output, max_side, levels, seeds, coverage):
    reconstruction = pycolmap.Reconstruction(str(model))
    def image_path(image):
        direct = root/image.name
        return direct if direct.is_file() else root/'images'/image.name
    available = [i for i in reconstruction.images.values() if image_path(i).is_file()]
    available.sort(key=lambda i:i.name)
    conditioning, heldout = partition_views([i.image_id for i in available])
    if len(conditioning) < 3 or len(heldout) < 2:
        raise ValueError('Need >=3 conditioning and >=2 held-out images')
    cond_set, test_set = set(conditioning), set(heldout)
    points = [p for _,p in sorted(reconstruction.points3D.items())
              if sum(e.image_id in cond_set for e in p.track.elements) >= 2
              and any(e.image_id in test_set for e in p.track.elements)]
    points = points[:10000]
    if len(points) < 20:
        raise ValueError(f'Too few common sparse tracks: {len(points)}')
    xyz = np.array([p.xyz for p in points])
    tracks = [{e.image_id for e in p.track.elements} for p in points]
    images, poses, intrinsics, masks = {}, {}, {}, {}
    output.mkdir(parents=True, exist_ok=True)
    for image in available:
        camera = reconstruction.cameras[image.camera_id]
        if camera.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise ValueError(f'Undistort {camera.model_name} before this pinhole diagnostic')
        rgb = np.asarray(Image.open(image_path(image)).convert('RGB'))
        height, width = rgb.shape[:2]
        if (width,height) != (camera.width,camera.height):
            raise ValueError('Image dimensions do not match COLMAP calibration')
        scale = min(1., max_side/max(height,width))
        shape = (round(width*scale),round(height*scale))
        rgb = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA).astype(np.float32)/255
        k = camera.calibration_matrix().copy()
        k[0] *= shape[0]/width
        k[1] *= shape[1]/height
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        pose = normalize_text_pose(pose)
        key = image.image_id
        images[key], poses[key], intrinsics[key] = rgb, pose, k
        masks[key] = np.array([key in t for t in tracks])
    references = []
    for key in heldout:
        uv, z = project(xyz, poses[key], intrinsics[key])
        rgb = images[key]
        values = cv2.remap(rgb, uv[:,0].astype('float32')[None], uv[:,1].astype('float32')[None], cv2.INTER_LINEAR)[0]
        valid = masks[key] & (z > 0) & (uv[:,0]>=1) & (uv[:,1]>=1) & (uv[:,0]<rgb.shape[1]-2) & (uv[:,1]<rgb.shape[0]-2)
        references.append(np.where(valid[:,None], values, np.nan))
    reference = np.nanmedian(references, axis=0)
    records = []
    for level in levels:
        for seed in seeds:
            colors, gradients, validities, measured_rms = [], [], [], []
            for key in conditioning:
                if not masks[key].any():
                    continue
                rgb, pose, k = images[key], poses[key], intrinsics[key]
                relevant = xyz[masks[key]]
                changed = perturb(pose, relevant, k, level, seed*10000+key)
                uv, z = project(xyz, changed, k)
                clean, _ = project(relevant, pose, k)
                altered, _ = project(relevant, changed, k)
                measured_rms.append(float(np.sqrt(np.mean(np.sum((clean-altered)**2,1)))))
                maps = (uv[:,0].astype('float32')[None], uv[:,1].astype('float32')[None])
                colors.append(cv2.remap(rgb, *maps, cv2.INTER_LINEAR)[0])
                gy,gx = np.gradient(rgb.mean(2))
                gradients.append(cv2.remap(np.hypot(gx,gy), *maps, cv2.INTER_LINEAR)[0])
                validities.append(masks[key] & (z>0) & (uv[:,0]>=1) & (uv[:,1]>=1)
                    & (uv[:,0]<rgb.shape[1]-2) & (uv[:,1]<rgb.shape[0]-2))
            colors, gradients, validities = np.stack(colors), np.stack(gradients), np.stack(validities)
            for fraction in coverage:
                comparison = compare_candidates(colors, gradients, validities, reference, fraction, level)
                for method, result in comparison.items():
                    accepted = result.pop('selected_points')
                    sources = result.pop('selected_sources')
                    if seed == seeds[0] and fraction == coverage[-1] and level in (0.,2.):
                        prediction = colors[sources,accepted]
                        # Swatches compare exactly the same sparse points, not a rendering.
                        panel = np.ones((80, max(1,len(accepted)),3), np.float32)
                        panel[:40] = reference[accepted][None]
                        panel[40:] = prediction[None]
                        panel = cv2.resize(panel,(1000,160),interpolation=cv2.INTER_NEAREST)
                        Image.fromarray(np.rint(panel*255).astype('uint8')).save(output/f'{method}_px{level:g}_swatches.png')
                    records.append(dict(method=method, pixel_rms=level, seed=seed,
                        measured_rms=float(np.mean(measured_rms)), requested_coverage=fraction, **result))
            print(f'{root.name}: {len(points)} tracks px={level} seed={seed}', flush=True)
    manifest = {'root':str(root), 'model':str(model), 'conditioning':conditioning, 'heldout':heldout,
        'tracks':len(points), 'working_max_side':max_side,
        'scope':'Sparse-track real photometric diagnostic, not mesh quality or character accuracy',
        'limitations':['SfM tracks are not independent surface ground truth',
            'Input track membership is candidate visibility; no true occlusion classification',
            'Reference is held-out RGB median, not a known radiometric texture',
            'No learned risk/graph result is claimed on these sparse tracks']}
    (output/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'records.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    lines = ['# Real sparse-track diagnostic', '', manifest['scope'], '',
        '| Method | Pixel RMS | Requested coverage | Actual coverage | Held-out RGB MAE |', '| --- | ---: | ---: | ---: | ---: |']
    for method in ('sharpest','consensus','uncertainty'):
        for level in levels:
            for fraction in coverage:
                subset = [r for r in records if r['method']==method and r['pixel_rms']==level and r['requested_coverage']==fraction]
                values = [r['heldout_rgb_mae'] for r in subset if r['heldout_rgb_mae'] is not None]
                lines.append(f"| {method} | {level:g} | {fraction:g} | {np.mean([r['coverage'] for r in subset]):.3f} | {np.mean(values):.5f} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-root', type=Path, required=True)
    parser.add_argument('--model',type=Path, required=True)
    parser.add_argument('--output',type=Path, required=True)
    parser.add_argument('--max-side',type=int,default=1280)
    parser.add_argument('--levels',type=float,nargs='+',default=[0.,.5,1.,2.,4.])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
    parser.add_argument('--coverage',type=float,nargs='+',default=[.5,.9])
    args = parser.parse_args()
    if (args.output/'records.json').exists():
        parser.error('Use a fresh output directory')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        run_scene(args.scene_root,args.model,args.output,args.max_side,args.levels,args.seeds,args.coverage)


if __name__ == '__main__':
    main()
