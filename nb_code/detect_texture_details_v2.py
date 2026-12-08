"""Cache input-only detail quadrilaterals; never store recognized transcripts."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


def detect(args):
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    cameras = list(bundle.cameras)
    if args.cameras is not None:
        cameras = [c for c in cameras if c.index in args.cameras]
        if {c.index for c in cameras} != set(args.cameras):
            raise ValueError('unknown camera index')
    config = {'max_side':args.max_side,'edges_only':args.edges_only,'protect_fraction':.15}
    images = {str(c.index):hash_file(c.image_path) for c in cameras}
    signature = fingerprint({'images':images,'config':config})
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if existing.get('fingerprint') != signature:
            raise ValueError('detection input/config changed; choose a fresh output file')
        print(f'Reuse verified input detections: {args.output}')
        return
    engine = None
    if not args.edges_only:
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    result = {}
    for camera in cameras:
        with Image.open(camera.image_path) as image:
            image = image.convert('RGB')
            scale = min(1.,args.max_side/max(image.size))
            width,height = round(image.width*scale),round(image.height*scale)
            pixels = np.asarray(image.resize((width,height),Image.Resampling.LANCZOS))
        detections = []
        if engine is not None:
            recognized,_ = engine(pixels[:,:,::-1].copy())
            for item in recognized or []:
                quad = np.asarray(item[0],float)/[width,height]
                center = quad.mean(0)
                quad = np.clip(center+1.15*(quad-center),0,1)
                detections.append({'quad_norm':quad.tolist(),'confidence':float(item[2]),'kind':'input_text_detector'})
        gray = cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray,60,150)
        connected = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(17,5)))
        contours,_ = cv2.findContours(connected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        boxes = sorted([cv2.boundingRect(c) for c in contours],key=lambda b:b[2]*b[3],reverse=True)
        for x,y,w,h in boxes[:150]:
            fraction = w*h/(width*height)
            if not .0002<=fraction<=.04 or w<15 or h<6:
                continue
            quad = np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],float)/[width,height]
            center = quad.mean(0)
            if any(cv2.pointPolygonTest(np.asarray(d['quad_norm'],np.float32),tuple(center),False)>=0 for d in detections):
                continue
            detections.append({'quad_norm':quad.tolist(),'confidence':.3,'kind':'input_edge_region'})
        result[str(camera.index)] = {'image_sha256':images[str(camera.index)],'detections':detections}
        print(f'camera {camera.index}: {len(detections)} input regions',flush=True)
    payload = {'schema_version':2,'scope':'conditioning input predictions, not ground truth',
        'transcripts_stored':False,'config':config,'fingerprint':signature,'cameras':result}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(payload,stream,indent=2,allow_nan=False)
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-side',type=int,default=1600)
    parser.add_argument('--cameras',type=int,nargs='+')
    parser.add_argument('--edges-only',action='store_true')
    args = parser.parse_args()
    if args.max_side<128:
        parser.error('max-side must be >=128')
    cv2.setNumThreads(1)
    detect(args)


if __name__ == '__main__':
    main()
