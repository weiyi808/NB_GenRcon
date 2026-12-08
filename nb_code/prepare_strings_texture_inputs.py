"""Pair full training RGB with full COLMAP intrinsics, not cropped-view metadata."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import pycolmap

from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


def prepare_texture_inputs(baseline, train_input, output, detections=None):
    baseline, train_input = Path(baseline).resolve(), Path(train_input).resolve()
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    split = json.loads((train_input/'split_manifest.json').read_text())
    args = json.loads((baseline/'args.json').read_text())
    if Path(args['path']).resolve() != train_input:
        raise ValueError('Baseline was not generated from this training input')
    model = pycolmap.Reconstruction(train_input/'colmap')
    images = sorted(model.images.values(),key=lambda i:i.name)
    if {i.name for i in images} != set(split['train']) or set(split['train']) & set(split['test']):
        raise ValueError('Training model and split manifest disagree')
    transform_path = baseline/'chunk_transforms.json'
    transforms = json.loads(transform_path.read_text())
    chunk0 = next(c for c in transforms['chunks'] if c['index']==0)
    chunk_to_world = np.linalg.inv(np.array(chunk0['M_original_to_chunk'],float))
    entries, hashes = [], {}
    for index, image in enumerate(images):
        camera = model.cameras[image.camera_id]
        if camera.model_name not in ('PINHOLE','SIMPLE_PINHOLE'):
            raise ValueError('Full RGB must be undistorted before texture input preparation')
        path = train_input/'rgb'/image.name
        with Image.open(path) as photo:
            if photo.size != (camera.width,camera.height):
                raise ValueError(f'Full RGB/calibration dimension mismatch: {image.name}')
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        intrinsics = np.diag([1/camera.width,1/camera.height,1.]) @ camera.calibration_matrix()
        entries.append(dict(img_path=str(path), intrinsics=intrinsics.tolist(),
                            extrinsics_c0=(pose@chunk_to_world).tolist()))
        hashes[str(index)] = hash_file(path)
    remapped = None
    if detections:
        detections = Path(detections)
        source = json.loads(detections.read_text())
        if source.get('schema_version')!=2 or source.get('transcripts_stored') is not False:
            raise ValueError('Only input-predicted, transcript-free detections are supported')
        old_hashes = {k:v['image_sha256'] for k,v in source['cameras'].items()}
        if source.get('fingerprint') != fingerprint({'images':old_hashes,'config':source['config']}):
            raise ValueError('Source detection fingerprint mismatch')
        by_hash = {}
        for key in sorted(source['cameras'],key=int):
            entry = source['cameras'][key]
            by_hash.setdefault(entry['image_sha256'],entry)
        if not set(hashes.values()) <= set(by_hash):
            raise ValueError('Source detections do not cover all training images')
        remapped = dict(schema_version=2, transcripts_stored=False,
            scope='conditioning input predictions, not ground truth', config=source['config'],
            cameras={k:by_hash[v] for k,v in hashes.items()},
            fingerprint=fingerprint({'images':hashes,'config':source['config']}),
            derived_from_sha256=hash_file(detections),
            remap_policy='same image bytes; first numeric source ID if duplicated')
    links = {'scene.glb':baseline/'glb_preview/scene.glb',
             'chunk_transforms.json':transform_path, 'clean_points.ply':baseline/'clean_points.ply'}
    for path in links.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.texture-inputs-',dir=output.parent) as temp:
        prepared = Path(temp)/'bundle'
        prepared.mkdir()
        for name,path in links.items():
            (prepared/name).symlink_to(path)
        (prepared/'cameras.json').write_text(json.dumps({'scene':entries,'chunks':[]},indent=2)+'\n')
        if remapped:
            (prepared/'input_detections.json').write_text(json.dumps(remapped,indent=2)+'\n')
        manifest = dict(baseline=str(baseline), training_input=str(train_input),
            image_count=len(entries), calibration='full RGB + full training COLMAP intrinsics',
            scene_glb_sha256=hash_file(links['scene.glb']),
            split_manifest_sha256=hash_file(train_input/'split_manifest.json'),
            note='Original cropped GenRecon camera metadata is not used for texture projection')
        (prepared/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        prepared.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir',type=Path,required=True)
    parser.add_argument('--train-input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--detections',type=Path)
    args = parser.parse_args()
    print(prepare_texture_inputs(args.baseline_dir,args.train_input,args.output,args.detections))


if __name__ == '__main__':
    main()
