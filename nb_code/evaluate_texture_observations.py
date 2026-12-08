"""Independent-annotation text integrity and physical-surface evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_reliability.evaluation_annotations import surface_image,text_masks,crop_region
from nb_code.texture_reliability.measured_evaluation import text_statistics,surface_statistics
from nb_code.texture_reliability.evaluation import OCR


def evaluate(args):
    book = json.loads(args.annotations.read_text())
    if book.get('role')!='evaluation_only' or book.get('schema_version')!=1:
        raise ValueError('evaluation-only annotation schema required')
    reviewed = book.get('review_status')=='reviewed' and bool(book.get('reviewer'))
    if not reviewed and not args.allow_provisional:
        raise ValueError('annotations need independent review; --allow-provisional is diagnostic only')
    declared_surfaces = {int(k) for k in book.get('surface_dictionary',{})}
    for entry in book['images'].values():
        for region in entry.get('surface_regions',[]):
            if region['surface_id'] not in declared_surfaces:
                raise ValueError('surface polygon ID is absent from the shared physical surface dictionary')
            if reviewed and not region.get('reviewed'):
                raise ValueError('surface polygons require independent review, not just a reviewed header')
    if args.output.exists():
        raise ValueError('evaluation outputs are immutable; choose a fresh directory')
    render = json.loads((args.render/'evidence_manifest.json').read_text())
    if render['part']!=args.part or render.get('annotations_used_in_render') is not False:
        raise ValueError('render part/scope differs from evaluation')
    for name,digest in render['files'].items():
        if hash_file(args.render/name)!=digest:
            raise ValueError(f'render evidence digest mismatch: {name}')
    cameras = {c.index:c for c in load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json').cameras}
    for identity,entry in book['images'].items():
        if hash_file(cameras[int(identity)].image_path)!=entry['image_sha256']:
            raise ValueError('evaluation reference photograph changed')
        if render['inputs']['images'].get(identity)!=entry['image_sha256']:
            raise ValueError('annotation and GLB source images differ')
    args.output.mkdir(parents=True)
    ocr = OCR(enabled=not args.no_ocr)
    if not args.no_ocr and ocr.engine is None:
        raise RuntimeError(f'OCR unavailable: {ocr.error}')
    ocr_identity = {'enabled':ocr.engine is not None}
    if ocr.engine is not None:
        from importlib.metadata import version
        import rapidocr_onnxruntime
        package = Path(rapidocr_onnxruntime.__file__).parent
        ocr_identity.update(package_version=version('rapidocr-onnxruntime'),runtime_version=version('onnxruntime'),
            config_sha256=hash_file(package/'config.yaml'),
            model_sha256={p.name:hash_file(p) for p in sorted((package/'models').glob('*.onnx'))})
    surface_cache = {}
    def surface_labels(camera_id):
        if camera_id not in surface_cache:
            c = cameras[camera_id]
            entry = book['images'].get(str(camera_id),{})
            definitions = entry.get('surface_regions',[])
            if reviewed and any(not d.get('reviewed') for d in definitions):
                raise ValueError('surface polygons require independent review')
            surface_cache[camera_id] = surface_image(definitions,(c.height,c.width))
        return surface_cache[camera_id]
    rows = []
    source_usage = Counter()
    for path in sorted(args.render.glob('camera*_evidence.npz')):
        camera_id = int(path.stem[6:9])
        if str(camera_id) not in book['images']:
            raise ValueError('missing evaluation reference camera annotation entry')
        entry = book['images'][str(camera_id)]
        with np.load(path,allow_pickle=False) as archive:
            visible,source_camera,source_pixel = archive['visible'],archive['source_camera'],archive['source_pixel']
        shape = visible.shape
        masks,truth,excluded = text_masks(entry['text_regions'],shape,args.part,reviewed)
        with Image.open(cameras[camera_id].image_path) as image:
            reference_rgb = np.asarray(image.convert('RGB'))
        definitions = {d['id']:d for d in entry['text_regions']}
        reference_ocr = {}
        if ocr.engine:
            for identity in truth:
                crop = crop_region(reference_rgb,definitions[identity]['quad_norm'],entry['image_size'])
                reference_ocr[identity] = ocr.read(crop.astype(np.float32)/255.)
                Image.fromarray(crop).save(args.output/f'{identity}_reference.png')
        methods = {}
        for method,filename in [('current','photo_native'),('original_prior','original_prior'),('previous_best','previous_best')]:
            rgb = np.asarray(Image.open(args.render/f'camera{camera_id:03d}_{filename}.png').convert('RGB'))
            recognized = {}
            if ocr.engine:
                for identity in truth:
                    crop = crop_region(rgb,definitions[identity]['quad_norm'],entry['image_size'])
                    recognized[identity] = ocr.read(crop.astype(np.float32)/255.)
                    Image.fromarray(crop).save(args.output/f'{identity}_{method}.png')
            sources = source_camera if method=='current' else np.full(shape,-1,np.int16)
            measured = text_statistics(masks,sources,visible,truth,
                recognized if ocr.engine else None,reference_ocr if ocr.engine else None,args.complete_threshold)
            if method=='previous_best':
                for key in ('text_region_coverage','partial_replacement_rate','complete_replacement_rate','fully_retained_rate',
                            'multi_source_region_rate','complete_readable_recovery_rate'):
                    measured[key] = None
                for region in measured['regions']:
                    for key in ('covered_pixels','coverage','complete_replacement','partial_replacement','source_cameras','source_switch_edges'):
                        region[key] = None
                measured['provenance_limitation'] = 'Legacy colored atlas diagnostics are not exact final bilinear sample provenance; replacement metrics unavailable'
            methods[method] = {'text':measured,'recognized':recognized,'reference_recognized':reference_ocr}
        target_labels = surface_image(entry.get('surface_regions',[]),shape)
        source_labels = np.zeros(shape,np.int32)
        accepted = visible&(source_camera>=0)
        for source in np.unique(source_camera[accepted]):
            selected = accepted&(source_camera==source)
            source_usage[int(source)] += int(selected.sum())
            pixels = source_pixel[selected]
            image = surface_labels(int(source))
            valid = np.isfinite(pixels).all(1)&(pixels[:,0]>=0)&(pixels[:,1]>=0)&(pixels[:,0]<image.shape[1])&(pixels[:,1]<image.shape[0])
            labels = np.full(len(pixels),-1,np.int32)
            xy = np.rint(pixels[valid]).astype(int)
            xy = np.clip(xy,[0,0],[image.shape[1]-1,image.shape[0]-1])
            labels[valid] = image[xy[:,1],xy[:,0]]
            source_labels[selected] = labels
        measured_surface = surface_statistics(accepted,target_labels,source_labels)
        methods['current']['surface'] = measured_surface
        rows.append({'camera':camera_id,'text_annotations':len(truth),'excluded':excluded,'methods':methods})
        print(f'camera {camera_id}: {len(truth)} text regions; independent surface labels {measured_surface["known_label_fraction"]}',flush=True)
    summary = {}
    for method in ('current','original_prior','previous_best'):
        texts = [r['methods'][method]['text'] for r in rows if r['text_annotations']]
        regions = [region for t in texts for region in t['regions']]
        count,characters = len(regions),sum(t['characters'] for t in texts)
        weighted = lambda key: sum(t[key]*t['characters'] for t in texts)/characters if characters and all(t[key] is not None for t in texts) else None
        summary[method] = {'view_text_regions':count,'characters':characters,'cer':weighted('cer'),'reference_cer':weighted('reference_cer'),
            'region_exact_accuracy':sum(t['region_exact_accuracy']*t['text_regions'] for t in texts)/count if count and all(t['region_exact_accuracy'] is not None for t in texts) else None,
            'text_region_coverage':sum(t['covered_text_region_pixels_union'] for t in texts)/sum(t['text_region_pixels_union'] for t in texts) if count and method!='previous_best' else None,
            'complete_replacement_rate':sum(r['complete_replacement'] for r in regions)/count if count and method!='previous_best' else None,
            'partial_replacement_rate':sum(r['partial_replacement'] for r in regions)/count if count and method!='previous_best' else None,
            'complete_readable_recovery_rate':sum(t['complete_readable_recovery_rate']*t['text_regions'] for t in texts)/count if count and all(t['complete_readable_recovery_rate'] is not None for t in texts) else None}
    surface_rows = [r['methods']['current']['surface'] for r in rows]
    accepted = sum(r['accepted_pixels'] for r in surface_rows)
    known = sum(r['known_surface_pixels'] for r in surface_rows)
    wrong = sum(r['wrong_surface_pixels'] for r in surface_rows)
    summary['current']['surface'] = {'accepted_pixels':accepted,'known_surface_pixels':known,'wrong_surface_pixels':wrong,
        'known_label_fraction':known/accepted if accepted else None,'wrong_surface_rate_known':wrong/known if known else None,
        'wrong_surface_lower_bound':wrong/accepted if accepted else None,'wrong_surface_upper_bound':(wrong+accepted-known)/accepted if accepted else None}
    if not rows:
        raise ValueError('no render evidence frames found')
    report = {'scope':'conditioning-view development; view-region-weighted, not unique physical word counts',
        'annotation_reviewed':bool(reviewed),'provisional':not reviewed,'quality_gate_passed':False,'part':args.part,
        'annotations_sha256':hash_file(args.annotations),'render_manifest_sha256':hash_file(args.render/'evidence_manifest.json'),
        'evaluator_sha256':hash_file(__file__),
        'helper_sha256':{name:hash_file(Path(__file__).parent/'texture_reliability'/name) for name in ['measured_evaluation.py','evaluation_annotations.py','evaluation.py']},
        'ocr_identity':ocr_identity,
        'required_source_cameras':[{'camera':camera,'accepted_pixels':count,
            'image_in_annotation_book':str(camera) in book['images'],
            'surface_polygon_count':len(book['images'].get(str(camera),{}).get('surface_regions',[]))}
            for camera,count in source_usage.most_common()],
        'complete_threshold':args.complete_threshold,'summary':summary,'views':rows,
        'limitations':['Text polygons are not glyph-core masks','Center-source surface identity is not a full bilinear-footprint proof',
            'Legacy best replacement/surface metrics unavailable without exact texture sample attribution',
            'Machine proposals omit missed text and cannot establish GT until independently reviewed',
            'Shared cross-chunk words require composite rendering and are separately excluded',
            'All input photos may have been used by original GenRecon; these are not unseen test views']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    lines = ['# Measured texture diagnostic','','PROVISIONAL: annotations not reviewed.' if not reviewed else 'Reviewed annotation diagnostic; not independent test-scene evidence.','',
        '| Method | Text region coverage | Complete replacement | Complete readable | CER | Reference CER |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    display = lambda v: 'N/A' if v is None else f'{v:.4f}'
    for method,data in summary.items():
        lines.append('| '+method+' | '+' | '.join(display(data[k]) for k in ('text_region_coverage','complete_replacement_rate','complete_readable_recovery_rate','cer','reference_cer'))+' |')
    lines += ['',f'Wrong-surface known-label rate: {display(summary["current"]["surface"]["wrong_surface_rate_known"])}.',
        f'Known-label fraction: {display(summary["current"]["surface"]["known_label_fraction"])}. Unknowns remain in conservative bounds.',
        'See report.json for denominators, exclusions, bounds and limitations.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--render',type=Path,required=True)
    parser.add_argument('--annotations',type=Path,required=True)
    parser.add_argument('--part',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--complete-threshold',type=float,default=.98)
    parser.add_argument('--allow-provisional',action='store_true')
    parser.add_argument('--no-ocr',action='store_true')
    evaluate(parser.parse_args())
