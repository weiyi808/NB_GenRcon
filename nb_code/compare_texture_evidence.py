"""Matched-frame PNG sheets from frozen actual-GLB evidence, not atlas proxies."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from nb_code.texture_reliability.protocol_v2 import hash_file


def create_sheet(images,labels):
    if not images or len(images)!=len(labels) or len({im.size for im in images})!=1:
        raise ValueError('nonempty equal-sized images and matching labels required')
    width,height = images[0].size
    result = Image.new('RGB',(width*len(images),height+28),'white')
    draw = ImageDraw.Draw(result)
    for index,(image,label) in enumerate(zip(images,labels)):
        draw.text((index*width+6,6),label,fill='black')
        result.paste(image,(index*width,28))
    return result


def comparison_inputs(baseline,control=None,fine=None,candidates=()):
    if candidates:
        if control is not None or fine is not None:
            raise ValueError('named candidates cannot be combined with legacy control/fine options')
        directories,labels = [baseline],['frozen current']
        for item in candidates:
            label,separator,directory = item.partition('=')
            if not separator or not label.strip() or not directory:
                raise ValueError('candidate must be LABEL=DIRECTORY')
            directories.append(Path(directory))
            labels.append(label)
        return directories,labels
    if control is None or fine is None:
        raise ValueError('provide named candidate(s), or both legacy control/fine directories')
    return [baseline,control,fine],['frozen current','typed 0.15 / text','typed 0.05 / detail']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--fine',type=Path)
    parser.add_argument('--candidate',action='append',default=[],help='LABEL=DIRECTORY, repeatable; mutually exclusive with control/fine')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    directories,labels = comparison_inputs(args.baseline,args.control,args.fine,args.candidate)
    manifests = [json.loads((d/'evidence_manifest.json').read_text()) for d in directories]
    for value in manifests[1:]:
        if any(value[k]!=manifests[0][k] for k in ('part','size')) or any(value['inputs'][k]!=manifests[0]['inputs'][k] for k in ('mesh','cameras','transforms')):
            raise ValueError('comparison render identity differs')
    args.output.mkdir(parents=True,exist_ok=False)
    for path in sorted(args.baseline.glob('camera*_evidence.npz')):
        prefix = path.stem[:9]
        with np.load(path,allow_pickle=False) as archive:
            mask = archive['visible']
        yy,xx = np.nonzero(mask)
        if not len(xx):
            continue
        box = (max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(mask.shape[1],int(xx.max())+9),min(mask.shape[0],int(yy.max())+9))
        images = []
        for directory,manifest in zip(directories,manifests):
            image_path = directory/f'{prefix}_photo_native.png'
            if hash_file(image_path)!=manifest['files'][image_path.name]:
                raise ValueError('comparison PNG digest mismatch')
            with Image.open(image_path) as image:
                images.append(image.convert('RGB').crop(box))
        create_sheet(images,labels).save(args.output/f'{prefix}_before_after.png')
    (args.output/'report.json').write_text(json.dumps({'scope':'development matched candidate comparison, no best promotion',
        'manifests':[hash_file(d/'evidence_manifest.json') for d in directories]},indent=2)+'\n')


if __name__=='__main__':
    main()
