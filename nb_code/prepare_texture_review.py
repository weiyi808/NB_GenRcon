"""Create input-only machine proposals for human evaluation annotation review."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_reliability.protocol_v2 import hash_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--render-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cameras',type=int,nargs='+',default=[11,26,42,44,48,51])
    parser.add_argument('--parts',nargs='+',default=['chunk_006','chunk_007'])
    parser.add_argument('--max-side',type=int,default=1536)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('review directory is immutable; choose a fresh output')
    import cv2
    from rapidocr_onnxruntime import RapidOCR
    cv2.setNumThreads(1)
    engine = RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    cameras = {c.index:c for c in load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json').cameras}
    args.output.mkdir(parents=True)
    book = {'schema_version':1,'role':'evaluation_only','scope':'conditioning_view_development',
        'review_status':'machine_proposed_not_ground_truth','reviewer':None,
        'surface_dictionary':{},'images':{},'part_assignment':'frozen geometry visibility proposal, requires review',
        'notes':['Review input images only; do not select boxes based on candidate quality.',
            'Add missed text, fix transcripts/parts, and annotate physical surface polygons in every used source camera.',
            'Surface ID 0 is unknown, positive IDs must identify the SAME physical surface across cameras.']}
    rows = ['# Evaluation Annotation Proposals','','These are not verified GT. Only input photographs are shown.','',
        '| Camera | ID | Proposed Parts | OCR proposal (review required) |','| --- | --- | --- | --- |']
    for index in args.cameras:
        camera = cameras[index]
        with Image.open(camera.image_path) as source:
            raw = source.convert('RGB')
            scale = min(1.,args.max_side/max(raw.size))
            image = raw.resize((round(raw.width*scale),round(raw.height*scale)),Image.Resampling.LANCZOS)
        pixels = np.asarray(image)
        found,_ = engine(pixels[:,:,::-1].copy())
        view = {'image_sha256':hash_file(camera.image_path),'image_size':[camera.width,camera.height],
            'text_regions':[],'surface_regions':[]}
        draw = ImageDraw.Draw(image)
        for number,item in enumerate(found or []):
            quad = np.asarray(item[0],np.float64)/[image.width,image.height]
            proposed_parts = []
            for part in args.parts:
                evidence = args.render_root/part/'baseline'/f'camera{index:03d}_evidence.npz'
                if evidence.is_file():
                    with np.load(evidence,allow_pickle=False) as archive:
                        visible = archive['visible']
                    mask = np.zeros(visible.shape,np.uint8)
                    cv2.fillConvexPoly(mask,np.rint(quad*[visible.shape[1],visible.shape[0]]).astype(np.int32),1)
                    if mask.any() and visible[mask>0].mean()>=.98:
                        proposed_parts.append(part)
            identity = f'c{index:03d}_t{number:03d}'
            view['text_regions'].append({'id':identity,'quad_norm':quad.tolist(),'transcript':str(item[1]),
                'confidence':float(item[2]),'parts':proposed_parts,'reviewed':False})
            points = [tuple(p) for p in item[0]]
            draw.line(points+[points[0]],fill='cyan',width=2)
            draw.text(points[0],identity,fill='yellow',stroke_width=1,stroke_fill='black')
            rows.append(f'| {index} | {identity} | {", ".join(proposed_parts) or "unassigned"} | {str(item[1]).replace("|","/")} |')
        image.save(args.output/f'camera{index:03d}_review.png')
        book['images'][str(index)] = view
        print(f'camera {index}: {len(view["text_regions"])} unreviewed text proposals',flush=True)
    (args.output/'annotations.proposed.json').write_text(json.dumps(book,indent=2,ensure_ascii=True)+'\n')
    (args.output/'review.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    main()
