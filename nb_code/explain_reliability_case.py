"""Export an inspectable matched-coverage synthetic failure case."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageDraw

from nb_code.texture_reliability.synthetic import make_fixture, render
from nb_code.texture_reliability.geometry import perturb
from nb_code.texture_reliability.policies import observations, choose_sources
from nb_code.texture_reliability.evaluation import OCR, metrics, replacement_statistics


def run(root, scene=9, level=2., coverage=.5):
    protocol = json.loads((root/'protocol.json').read_text())
    selected = json.loads((root/'validation_selection.json').read_text())
    fixture = make_fixture(scene,protocol['size'])
    ids = [i for i in range(24) if i%6<4]
    frames = [render(fixture, fixture.poses[i]) for i in ids]
    points = fixture.points()[::max(1,protocol['size']**2//256)]
    poses = [perturb(fixture.poses[i],points,fixture.intrinsics,level,i,kind='rotation') for i in ids]
    data = observations(fixture,[f[0] for f in frames],poses,level)
    truth_ids = [(p,f[1]) for p,f in zip(poses,frames)]
    coefficients = np.load(root/'risk_coefficients.npy')
    outputs = {'Ground truth': fixture.texture,'Synthetic prior':fixture.prior}
    measurements = {}
    directory = root/f'case_scene{scene:02d}_rotation_px{level:g}_coverage{coverage:g}'
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/'diagnostic_candidates_v1.npz',
        camera_ids=np.array(ids), poses=np.stack(poses), colors=data['colors'],
        state=data['state'], valid=data['valid'], visibility_proxy=data['visibility_proxy'],
        features=data['features'], synthetic_prior=fixture.prior)
    ocr = OCR()
    for method in ('hard_tuned','uncertainty','risk','risk_graph'):
        output,support,labels = choose_sources(fixture,data,method,coverage,coefficients,
            selected['threshold'],smoothness=selected['smoothness'] if method=='risk_graph' else 0.)
        outputs[method] = output
        measured = metrics(fixture,output,support,labels,data,truth_ids,ocr)
        measured.update(replacement_statistics(output,fixture.prior,fixture.texture,support,fixture.text_mask))
        measurements[method] = measured
        Image.fromarray(np.rint(output*255).astype('uint8')).save(directory/f'{method}.png')
        colors = np.random.default_rng(123).random((len(ids),3))[labels]
        colors[~support] = .15
        Image.fromarray(np.rint(colors*255).astype('uint8')).save(directory/f'{method}_sources.png')
        decision = np.full_like(output,[.8,.3,.3])
        decision[support] = [.2,.65,.35]
        Image.fromarray(np.rint(decision*255).astype('uint8')).save(directory/f'{method}_support.png')
    size = protocol['size']
    canvas = Image.new('RGB',(3*size,2*(size+28)), 'white')
    draw = ImageDraw.Draw(canvas)
    for index,(name,pixels) in enumerate(outputs.items()):
        x,y = index%3*size,index//3*(size+28)
        draw.text((x+8,y+7),name,fill='black')
        canvas.paste(Image.fromarray(np.rint(pixels*255).astype('uint8')),(x,y+28))
    canvas.save(directory/'comparison.png')
    (directory/'metrics.json').write_text(json.dumps(measurements,indent=2)+'\n')
    lines = ['# Matched-coverage synthetic case','',
        'Controlled plane, not a GenRecon reconstruction. Risk fitting used other scenes only.',
        'Support maps: green = observation replacement, red = keep synthetic prior.',
        'Source maps: color = camera identity, dark = prior. No RGB averaging.', '',
        'diagnostic_candidates_v1.npz retains candidate evidence without ground-truth RGB; this is not a decoder cache.', '',
        '| Method | Coverage | Text coverage | CER | Wrong surface | Worsened accepted pixels |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method,m in measurements.items():
        lines.append('| '+method+' | '+' | '.join(f'{m[k]:.5f}' if m[k] is not None else 'N/A'
            for k in ('coverage','text_coverage','cer','wrong_surface_fraction','accepted_worsened_fraction'))+' |')
    (directory/'README.md').write_text('\n'.join(lines)+'\n')
    print(directory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--scene',type=int,default=9)
    parser.add_argument('--pixel-rms',type=float,default=2.)
    parser.add_argument('--coverage',type=float,default=.5)
    args = parser.parse_args()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        run(args.pilot,args.scene,args.pixel_rms,args.coverage)
