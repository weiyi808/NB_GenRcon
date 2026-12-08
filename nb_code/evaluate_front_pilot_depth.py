"""Held-out depth diagnostics in released normalized units, not paper scores."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.front_pilot_contract import verify_asset, verify_heldout_cameras, verify_prepared_input


def depth_statistics(reference, prediction):
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    if reference.shape != prediction.shape:
        raise ValueError('Depth arrays must have identical shape')
    truth = np.isfinite(reference) & (reference > 0) & (reference < 10000)
    predicted = np.isfinite(prediction) & (prediction > 0) & (prediction < 10000)
    common = truth & predicted
    delta = prediction[common].astype(np.float64)-reference[common].astype(np.float64)
    return dict(mae_release_units=float(np.abs(delta).mean()) if len(delta) else None,
                rmse_release_units=float(np.sqrt(np.square(delta).mean())) if len(delta) else None,
                absrel=float((np.abs(delta)/reference[common]).mean()) if len(delta) else None,
                completeness=float(common.sum()/truth.sum()) if truth.any() else None,
                gt_pixels=int(truth.sum()), predicted_pixels=int(predicted.sum()),
                common_pixels=int(common.sum()))


def evaluate(args):
    import OpenEXR
    import trimesh
    from nb_code.texture_reliability.visibility import ExactVisibility
    if args.output.exists():
        raise FileExistsError('Choose a fresh diagnostic output directory')
    if not 1 <= args.stride <= 64:
        raise ValueError('Stride must be 1..64')
    split = verify_prepared_input(args.input)
    if (split['paper_reproduction'] is not False or split['train_indices'] != list(range(8)) or
            split['test_indices'] != [8, 9, 10] or
            split['source_manifest_sha256'] != hash_file(args.source/'manifest.json')):
        raise ValueError('Frozen pilot split/source identity differs')
    source_manifest = json.loads((args.source/'manifest.json').read_text())
    verify_asset(args.source, source_manifest, 'render', 'meta.json')
    source_metadata = json.loads((args.source/'render/meta.json').read_text())
    verify_heldout_cameras(args.source, split, source_metadata)
    mesh = trimesh.load(args.mesh, force='mesh', process=False)
    rays = ExactVisibility(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    references, predictions, rows, outputs = [], [], [], []
    sources = {}
    for camera in split['test_cameras']:
        match = re.fullmatch(r'render_(\d{4})\.webp', camera['name'])
        if match is None:
            raise ValueError('Unexpected released frame name')
        index = match[1]
        path = args.source/'render'/f'depth_{index}.exr'
        verify_asset(args.source, source_manifest, 'render', path.name)
        with OpenEXR.File(str(path)) as image:
            channels = list(image.channels().values())
            if len(channels) != 1:
                raise ValueError('Single depth or replicated RGB channel required')
            depth = channels[0].pixels.copy()
        if depth.ndim == 3:
            if not np.array_equal(depth[..., 0], depth[..., 1]) or not np.array_equal(depth[..., 0], depth[..., 2]):
                raise ValueError('Replicated depth channels required')
            depth = depth[..., 0]
        if depth.shape != (camera['height'], camera['width']):
            raise ValueError('Depth/camera dimensions differ')
        yy, xx = np.mgrid[0:camera['height']:args.stride, 0:camera['width']:args.stride]
        reference = depth[yy, xx].copy()
        reference[~np.isfinite(reference) | (reference <= 0) | (reference >= 10000.)] = 0
        k, pose = np.asarray(camera['intrinsics']), np.asarray(camera['world_to_camera'])
        directions = np.column_stack(((xx.ravel()+.5-k[0, 2])/k[0, 0],
                                      (yy.ravel()+.5-k[1, 2])/k[1, 1], np.ones(xx.size)))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        origin = np.linalg.solve(pose[:3, :3], -pose[:3, 3])
        world_directions = np.linalg.solve(pose[:3, :3], directions.T).T
        length = np.linalg.norm(world_directions, axis=1)
        world_directions /= length[:, None]
        hit = rays.classify(origin[None]+world_directions, origin)
        prediction = (hit['ray_parameter']*directions[:, 2]/length).reshape(reference.shape)
        prediction[~np.isfinite(prediction) | (prediction <= 0)] = 0
        scores = depth_statistics(reference, prediction)
        rows.append(dict(name=camera['name'], **scores))
        references.append(reference.ravel())
        predictions.append(prediction.ravel())
        outputs.append((index, reference, prediction))
        sources[path.name] = hash_file(path)
        print(json.dumps(rows[-1]), flush=True)
    pooled = depth_statistics(np.concatenate(references), np.concatenate(predictions))
    report = dict(scope='original-code synthetic pilot depth diagnostic; NOT paper reproduction',
                  paper_reproduction=False, units='MIDI normalized release units, NOT meters',
                  protocol=dict(views=3, indices=[8, 9, 10], stride=args.stride,
                                resolution='native pixel-center rays sampled at fixed stride; not paper resolution',
                                aggregation='errors pooled across all common-valid frame pixels',
                                missing_predictions='reported through completeness, not zero error',
                                depth='camera Z, not Euclidean ray distance'),
                  inputs=dict(mesh_sha256=hash_file(args.mesh), split_sha256=hash_file(args.input/'split_manifest.json'),
                              source_manifest_sha256=hash_file(args.source/'manifest.json'),
                              gt_depth_sha256=sources, code_sha256=hash_file(__file__)),
                  vertices=len(mesh.vertices), faces=len(mesh.faces), pooled=pooled, per_view=rows,
                  limitations=['Not a verified GenRecon held-out scene or official view list',
                               'No verified conversion to meters; no comparison to meter-valued paper tables',
                               'No official GT masking/observation-envelope implementation',
                               'No RGB, normal, perceptual or 3D benchmark metrics claimed'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pilot-depth-', dir=args.output.parent) as temporary:
        stage = Path(temporary)/'results'
        stage.mkdir()
        for index, reference, prediction in outputs:
            valid = reference > 0
            upper = max(float(np.quantile(reference[valid], .99)), 1e-6)
            panels = []
            for image in [reference, prediction]:
                pixels = np.rint(np.clip(image/upper, 0, 1)*255).astype(np.uint8)
                panels.append(Image.fromarray(pixels).convert('RGB'))
            width, height = panels[0].size
            sheet = Image.new('RGB', (2*width, height+24), 'white')
            sheet.paste(panels[0], (0, 24))
            sheet.paste(panels[1], (width, 24))
            draw = ImageDraw.Draw(sheet)
            draw.text((4, 5), 'GT depth (display only)', fill='black')
            draw.text((width+4, 5), 'original GenRecon', fill='black')
            sheet.save(stage/f'depth_{index}_comparison.png')
            np.savez_compressed(stage/f'depth_{index}.npz', reference=reference, prediction=prediction)
        report['artifacts'] = {path.name:hash_file(path) for path in stage.iterdir()}
        (stage/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        (stage/'README.md').write_text('# Original GenRecon synthetic pilot depth diagnostic\n\n'
            'Three held-out views; no test depth enters the input point prior.\n'
            'Errors use normalized release units, NOT meters. This is NOT paper reproduction.\n'
            'The comparison PNG uses a common GT-derived display scale only; metrics use raw depth.\n\n'
            'Pooled results:\n\n```json\n'+json.dumps(pooled, indent=2)+'\n```\n')
        shutil.copytree(stage, args.output)
    print(json.dumps(pooled, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'input', 'mesh', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--stride', type=int, default=4)
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
