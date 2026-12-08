"""Generate equal-coverage real-data curves and an evidence-scoped summary."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


COLORS = {'sharpest': '#bc3d33', 'consensus': '#28754d', 'uncertainty': '#3766ba'}


def summarize(root):
    summaries = []
    directories = sorted(p.parent for p in root.glob('real_*/records.json'))
    for directory in directories:
        records = json.loads((directory/'records.json').read_text())
        protocol = json.loads((directory/'protocol.json').read_text())
        coverages = sorted({r['requested_coverage'] for r in records})
        image = Image.new('RGB', (1000,370*len(coverages)), 'white')
        draw = ImageDraw.Draw(image)
        for row, coverage in enumerate(coverages):
            subset = [r for r in records if r['requested_coverage']==coverage]
            levels = sorted({r['pixel_rms'] for r in subset})
            maximum = max(r['heldout_rgb_mae'] for r in subset if r['heldout_rgb_mae'] is not None)*1.1
            top, left, bottom, right = row*370+50, 85, row*370+300, 950
            draw.text((left,top-30), f'{directory.name} / requested coverage {coverage:g}', fill='black')
            for t in np.linspace(0, maximum, 5):
                y = bottom-t/maximum*(bottom-top)
                draw.line((left,y,right,y), fill='#dddddd')
                draw.text((5,y-5),f'{t:.3f}',fill='black')
            for level in levels:
                x = left+level/max(levels)*(right-left)
                draw.text((x-5,bottom+10),f'{level:g}',fill='black')
            draw.text((left,bottom+35),'Measured target reprojection RMS (working-resolution pixels)',fill='black')
            for index,(method,color) in enumerate(COLORS.items()):
                points = []
                for level in levels:
                    rows = [r for r in subset if r['method']==method and r['pixel_rms']==level]
                    values = [r['heldout_rgb_mae'] for r in rows if r['heldout_rgb_mae'] is not None]
                    if not values:
                        continue
                    mean = float(np.mean(values))
                    point = (left+level/max(levels)*(right-left),bottom-mean/maximum*(bottom-top))
                    points.append(point)
                    summaries.append(dict(scene=directory.name, method=method, requested_coverage=coverage,
                        pixel_rms=level, mean_mae=mean, seed_std=float(np.std(values)),
                        seeds=len(values), tracks=protocol['tracks']))
                    draw.ellipse((point[0]-3,point[1]-3,point[0]+3,point[1]+3), fill=color)
                if len(points)>1:
                    draw.line(points,fill=color,width=3)
                draw.text((left+index*240,top-15),method,fill=color)
        image.save(directory/'pose_sensitivity.png')
        # Rewrite older reports that averaged distinct coverage requests together.
        lines = ['# Real sparse-track diagnostic','',protocol['scope'],'',
            '| Method | Requested coverage | RMS px | Held-out RGB MAE | Seed SD |',
            '| --- | ---: | ---: | ---: | ---: |']
        for r in summaries:
            if r['scene'] == directory.name:
                lines.append(f"| {r['method']} | {r['requested_coverage']:g} | {r['pixel_rms']:g} | {r['mean_mae']:.5f} | {r['seed_std']:.5f} |")
        (directory/'report.md').write_text('\n'.join(lines)+'\n')
    (root/'real_summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    lines = ['# Multi-dataset diagnostic index','',
        'These are sparse-track diagnostics, not complete GenRecon mesh or OCR benchmarks.','']
    for directory in directories:
        lines.append(f'- [{directory.name}]({directory.name}/report.md), [curves]({directory.name}/pose_sensitivity.png)')
    pilot = root/'pilot_v2_256_ocr'
    if (pilot/'gate.json').exists():
        from nb_code.texture_reliability.evaluation import decision_gate
        records = [json.loads(line) for line in (pilot/'records.jsonl').open()]
        gate = decision_gate(records)
        # Preserve the experiment's original gate; record later policy checks
        # separately so analysis never silently overwrites raw experiment output.
        (pilot/'gate_rechecked.json').write_text(json.dumps(gate,indent=2)+'\n')
        lines += ['',f"Synthetic mechanism gate: {gate['mechanism_gate_passed']}.",
            f"Network training permitted: {gate['network_training_allowed']}.",gate['reason'],
            '', '[Controlled pilot](pilot_v2_256_ocr/report.md)',
            '[Current gate recheck](pilot_v2_256_ocr/gate_rechecked.json)',
            'Original pilot records are preserved. Scene11 clear-reference OCR CER is 0.35; do not interpret its CER as texture-only error.']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    print(f'{len(directories)} scenes; {len(summaries)} grouped measurements; {root}/README.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('output/reliability_research'))
    summarize(parser.parse_args().root)
