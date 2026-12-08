"""Compose matched fixed-view reference/original/method panels, without metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nb_code.texture_reliability.protocol_v2 import hash_file


def compare_previews(baseline, method, output, *, baseline_label='original GenRecon',
                     method_label='observation texture pilot', reference_label=None):
    baseline,method,output = Path(baseline),Path(method),Path(output)
    if output.exists():
        raise FileExistsError(output)
    a,b = [json.loads((p/'report.json').read_text()) for p in (baseline,method)]
    roles = [r.get('view_role', 'heldout') for r in (a, b)]
    if roles[0] != roles[1] or roles[0] not in {'heldout', 'conditioning'}:
        raise ValueError('Comparison render view roles must match')
    if roles[0] == 'conditioning':
        safe_label = 'conditioning input (not held out)'
        if reference_label not in (None, safe_label):
            raise ValueError('Conditioning inputs cannot be relabeled as held-out references')
        reference_label = safe_label
    elif reference_label is None:
        reference_label = 'held-out reference'
    key = lambda r:(r['name'],r['test_index'],r['size'])
    if a['manifest_sha256']!=b['manifest_sha256'] or list(map(key,a['records']))!=list(map(key,b['records'])):
        raise ValueError('Camera manifests or selected views differ')
    records = []
    for record in a['records']:
        name = Path(record['name']).stem
        images = []
        for path in [baseline/f'{name}_reference.png',method/f'{name}_reference.png',
                     baseline/f'{name}_render.png',method/f'{name}_render.png']:
            with Image.open(path) as photo:
                images.append(photo.convert('RGB').copy())
        if not np.array_equal(np.asarray(images[0]),np.asarray(images[1])):
            raise ValueError('Reference image pixels differ')
        if any(image.size!=tuple(record['size']) for image in images):
            raise ValueError('Image dimensions differ from camera report')
        masks = []
        for folder in (baseline,method):
            with Image.open(folder/f'{name}_visible.png') as mask:
                if mask.size!=tuple(record['size']):
                    raise ValueError('Visibility-mask dimensions differ from camera report')
                masks.append(np.asarray(mask.convert('L'))>0)
        records.append(dict(name=record['name'],geometry_mask_equal=np.array_equal(*masks),
                            different_mask_pixels=int(np.count_nonzero(masks[0]!=masks[1]))))
        output.mkdir(parents=True,exist_ok=True)
        width,height = images[0].size
        sheet = Image.new('RGB',(width*3,height+28),'white')
        draw = ImageDraw.Draw(sheet)
        panels = [(reference_label,images[0]),(baseline_label,images[2]),
                  (method_label,images[3])]
        for index,(label,image) in enumerate(panels):
            draw.text((index*width+6,6),label,fill='black')
            sheet.paste(image,(index*width,28))
        sheet.save(output/f'{name}_reference_original_method.png')
    report = dict(scope='fixed development-view inspection; not OCR/accuracy metrics',
                  panel_labels=[reference_label,baseline_label,method_label],
                  baseline_report_sha256=hash_file(baseline/'report.json'),
                  method_report_sha256=hash_file(method/'report.json'),records=records,
                  artifacts={p.name:hash_file(p) for p in sorted(output.glob('*.png'))})
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--method',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline-label',default='original GenRecon')
    parser.add_argument('--method-label',default='observation texture pilot')
    parser.add_argument('--reference-label',help='Default derived from render role; conditioning labels cannot claim held-out data')
    args = parser.parse_args()
    print(compare_previews(args.baseline,args.method,args.output,
                           baseline_label=args.baseline_label,method_label=args.method_label,
                           reference_label=args.reference_label)['records'])


if __name__ == '__main__':
    main()
