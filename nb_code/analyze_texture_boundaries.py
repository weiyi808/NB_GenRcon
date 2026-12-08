"""Diagnose actual GLB fallback and source boundaries before changing selection."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from nb_code.texture_reliability.boundary_analysis import boundary_statistics,check_analysis_mapping,check_render_attribution
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_reliability.artifact_integrity import verify_artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--export',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-repartition',action='store_true',help='Analyze changed atoms in the frozen reference physical partition; geometry/source identity still required')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('analysis is immutable; choose fresh output')
    raw = json.loads((args.selection/'report.json').read_text())
    with np.load(args.selection/'regions_and_decisions.npz',allow_pickle=False) as archive:
        state = {k:archive[k] for k in archive.files}
    base = Path(raw['base'])
    base_report = json.loads((base/'report.json').read_text())
    manifest = json.loads((args.render/'evidence_manifest.json').read_text())
    verify_artifacts(args.render,manifest,'files')
    exported = json.loads((args.export/'report.json').read_text())
    if hash_file(args.export/f'{base_report["config"]["part"]}_photo_native.glb')!=exported['glb_sha256']:
        raise ValueError('analysis GLB digest differs from export')
    if 'artifacts' in exported:
        verify_artifacts(args.export,exported)
    with np.load(base/'regions_and_decisions.npz',allow_pickle=False) as archive:
        geometric_feasible = archive['feasible'][:,1:].any(1)
        represented = np.bincount(archive['sample_atoms'],minlength=len(state['labels']))>0
    with np.load(args.export/'decisions.npz',allow_pickle=False) as archive:
        attribution = {k:archive[k] for k in archive.files}
    repartitioned = check_analysis_mapping(state,attribution,manifest,exported,base_report,args.allow_repartition)
    allowed = state['feasible'][:,1:].any(1)
    args.output.mkdir(parents=True)
    reports = []
    palette = np.random.default_rng(19).integers(60,245,(max(100,len(state['labels'])+1),3),dtype=np.uint8)
    for path in sorted(args.render.glob('camera*_evidence.npz')):
        if path.name not in manifest['files'] or f'{path.stem[:9]}_photo_native.png' not in manifest['files']:
            raise ValueError('analysis input is not declared in the render manifest')
        with np.load(path,allow_pickle=False) as archive:
            check_render_attribution(archive,attribution)
            visible,sources,faces = archive['visible'],archive['source_camera'],archive['original_face_ids']
        atoms = np.full(faces.shape,-1,np.int32)
        atoms[visible] = state['face_atom'][faces[visible]]
        surfaces = np.full(faces.shape,-1,np.int32)
        surfaces[visible] = state['atom_surface'][atoms[visible]]
        analysis = boundary_statistics(visible,sources,surfaces)
        prefix = path.stem[:9]
        rgb = np.asarray(Image.open(args.render/f'{prefix}_photo_native.png').convert('RGB')).copy()
        overlay = rgb.copy()
        overlay[analysis['masks']['camera_switch_edges']] = [30,255,60]
        overlay[analysis['masks']['new_prior_edges']] = [255,20,230]
        Image.fromarray(overlay).save(args.output/f'{prefix}_boundaries.png')
        colors = np.full(rgb.shape,30,np.uint8)
        colors[visible] = [90,90,90]
        projected = visible&(sources>=0)
        colors[projected] = palette[sources[projected]]
        Image.fromarray(colors).save(args.output/f'{prefix}_sources.png')
        physical = np.full(rgb.shape,30,np.uint8)
        physical[visible] = palette[surfaces[visible]%len(palette)]
        Image.fromarray(physical).save(args.output/f'{prefix}_physical.png')
        fallback = visible&(sources<0)
        pixels = np.bincount(atoms[fallback],minlength=len(state['labels']))
        candidates = np.argsort(pixels)[::-1]
        top = []
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for atom in candidates[:20]:
            if pixels[atom]==0:
                continue
            category = ('unrepresented' if not represented[atom] else 'no_complete_geometric_candidate' if not geometric_feasible[atom]
                else 'policy_disabled' if not allowed[atom] else 'eligible_but_retained_or_export_rejected')
            top.append({'atom':int(atom),'visible_pixels':int(pixels[atom]),'surface':int(state['atom_surface'][atom]),
                'category':category,'is_predicted_text':bool(state['is_predicted_text'][atom]),
                'input_detail':bool(state['is_input_detail'][atom]),'area':float(state['atom_area'][atom]),
                'complete_policy_cameras':state['camera_ids'][state['feasible'][atom,1:]].tolist()})
            y,x = np.nonzero((atoms==atom)&fallback)
            draw.text((float(x.mean()),float(y.mean())),str(atom),fill='yellow',stroke_width=1,stroke_fill='black')
        image.save(args.output/f'{prefix}_fallback_atoms.png')
        categories = {}
        for category,mask in [('unrepresented',~represented),('no_complete_geometric_candidate',represented&~geometric_feasible),
            ('policy_disabled',represented&geometric_feasible&~allowed),('eligible_but_retained_or_export_rejected',represented&allowed)]:
            categories[category] = int(pixels[mask].sum())
        surface_ids,surface_pixels = np.unique(surfaces[visible],return_counts=True)
        dominant = []
        for rank in np.argsort(surface_pixels)[-10:][::-1]:
            identity = int(surface_ids[rank])
            scope = visible&(surfaces==identity)
            local = boundary_statistics(scope,sources,surfaces)
            dominant.append({'surface':identity,'visible_pixels':int(scope.sum()),
                'projected_fraction':float((sources[scope]>=0).mean()),'boundaries':local['counts']})
        reports.append({'camera':int(prefix[6:]),'visible_pixels':int(visible.sum()),'projected_pixels':int(projected.sum()),
            'boundaries':analysis['counts'],'fallback_pixel_causes':categories,'largest_fallback_atoms':top,
            'dominant_physical_surfaces':dominant,
            'projected_camera_pixels':{str(i):int((sources[projected]==i).sum()) for i in np.unique(sources[projected])}})
    report = {'scope':'mechanism diagnosis on actual GLB, not independent accuracy or wrong-surface GT',
        'reference_atom_partition_used':repartitioned,
        'legacy_export_attribution_without_digest':'artifacts' not in exported,
        'render_manifest_sha256':hash_file(args.render/'evidence_manifest.json'),
        'fallback_cause_scope':'reference partition feasibility; not a new-domain acceptance claim' if repartitioned else 'current selection partition feasibility',
        'selection_sha256':hash_file(args.selection/'report.json'),'export_sha256':hash_file(args.export/'report.json'),
        'legend':{'magenta':'new/prior boundary','green':'camera switch inside projected support'},'views':reports}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{k:v[k] for k in ('camera','boundaries','fallback_pixel_causes')} for v in reports],indent=2))


if __name__=='__main__':
    main()
