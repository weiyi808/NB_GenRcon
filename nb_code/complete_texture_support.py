"""Fill only complete-source atomic holes using compatible neighboring input colors."""
import argparse
import json
from pathlib import Path

import numpy as np

from nb_code.texture_reliability.holes import enclosed_source_holes, compatible_offset
from nb_code.texture_reliability.candidates_v2 import load_candidate_cache
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--original-selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-color-error',type=float,default=6.)
    parser.add_argument('--validated-export',type=Path,help='Feed stricter face-interior export rejections back into source proposals')
    args = parser.parse_args()
    parent = json.loads((args.selection/'report.json').read_text())
    for directory,report in ((args.selection,parent),(args.original_selection,json.loads((args.original_selection/'report.json').read_text()))):
        if any(hash_file(directory/k)!=v for k,v in report['artifacts'].items()):
            raise ValueError('source selection artifact digest mismatch')
    base_dir = Path(parent['base'])
    base = json.loads((base_dir/'report.json').read_text())
    with np.load(args.selection/'regions_and_decisions.npz',allow_pickle=False) as archive:
        state = {k:archive[k] for k in archive.files}
    with np.load(args.original_selection/'regions_and_decisions.npz',allow_pickle=False) as archive:
        original = {k:archive[k] for k in archive.files}
    with np.load(base_dir/'regions_and_decisions.npz',allow_pickle=False) as archive:
        if any(not np.array_equal(archive[k],state[k]) for k in ('sample_atoms','sample_offsets','face_atom','camera_ids')):
            raise ValueError('producer sample order differs from atomic selection')
    if any(not np.array_equal(original[k],state[k]) for k in ('face_atom','camera_ids','sample_atoms','sample_offsets')):
        raise ValueError('fallback source partitions differ')
    signature = fingerprint({'selection':hash_file(args.selection/'report.json'),
        'state':hash_file(args.selection/'regions_and_decisions.npz'),
        'original':hash_file(args.original_selection/'regions_and_decisions.npz'),
        'max_color_error':args.max_color_error,'code':hash_file(__file__),
        'validated_export':hash_file(args.validated_export/'report.json') if args.validated_export else None,
        'helper':hash_file(Path(__file__).parent/'texture_reliability'/'holes.py')})
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():
        old = json.loads((args.output/'report.json').read_text())
        if old['fingerprint']!=signature or any(hash_file(args.output/k)!=v for k,v in old['artifacts'].items()):
            raise ValueError('support completion changed; choose fresh directory')
        print(f'Reuse support completion {args.output}')
        return
    labels = state['labels'].copy()
    colors = state.get('atom_color_offsets',np.zeros((len(labels),3),np.int16)).copy()
    excluded = state.get('source_rejections',np.empty((0,2),np.int64))
    if args.validated_export:
        validation = json.loads((args.validated_export/'report.json').read_text())
        glbs = list(args.validated_export.glob('*_photo_native.glb'))
        if len(glbs)!=1 or hash_file(glbs[0])!=validation['glb_sha256']:
            raise ValueError('validated export GLB digest mismatch')
        rejected = np.array([[p['atom'],p['label']] for p in validation['rejected_atomic_sources']],np.int64).reshape(-1,2)
        rejected = np.unique(rejected,axis=0)
        for atom,label in rejected:
            if labels[atom]!=label:
                raise ValueError('export rejection does not match parent source')
            labels[atom] = 0
        with np.load(args.validated_export/'decisions.npz',allow_pickle=False) as decisions:
            if not np.array_equal(decisions['atom_labels'],labels) or not np.array_equal(decisions['face_atom'],state['face_atom']):
                raise ValueError('validated export partition mismatch')
        excluded = np.unique(np.concatenate((excluded,rejected)),axis=0)
    for atom,label in excluded:
        original['feasible'][atom,label] = False
    colors[labels==0] = 0
    cached = {}
    metadata = {'scope':'development_only','source_hashes':base['inputs'],'config':base['config']}
    def observation(label):
        camera = int(state['camera_ids'][label-1])
        if camera not in cached:
            cached[camera] = load_candidate_cache(base_dir/'candidates'/f'camera_{camera:03d}',{**metadata,'camera_index':camera})
            if cached[camera]['valid'].shape!=state['sample_atoms'].shape:
                raise ValueError('candidate sample count differs from atomic selection')
        return cached[camera]
    neighbors = [[] for _ in labels]
    for a,b in state['edges']:
        neighbors[a].append(int(b))
        neighbors[b].append(int(a))
    fills = []
    for atom,anchor in enclosed_source_holes(labels,state['edges']).items():
        ring = np.array([i for i in neighbors[atom] if labels[i]==anchor and not state['is_predicted_text'][i]],int)
        if not len(ring):
            continue
        sample_mask = np.isin(state['sample_atoms'],ring)
        a = observation(anchor)
        best = None
        for label in np.flatnonzero(original['feasible'][atom,1:])+1:
            if label==anchor:
                continue
            candidate = observation(int(label))
            overlap = sample_mask&a['valid']&candidate['valid']
            if overlap.sum()<32:
                continue
            shift,error = compatible_offset(a['colors'][overlap],candidate['colors'][overlap])
            if error>args.max_color_error:
                continue
            score = error+.02*float(np.abs(shift).mean())+.1*(1-original['view_quality'][label-1,atom])
            if best is None or score<best[0]:
                best = score,int(label),shift,error
        if best is not None:
            _,label,shift,error = best
            labels[atom] = label
            colors[atom] = shift
            fills.append({'atom':atom,'anchor_camera':int(state['camera_ids'][anchor-1]),
                'camera':int(state['camera_ids'][label-1]),'offset':shift.tolist(),'background_error_rgb8':error})
    feasible = np.zeros_like(state['feasible'])
    feasible[:,0] = True
    feasible[np.arange(len(labels)),labels] = True
    # New sources are locked per atom; later validation may reject to prior but
    # cannot silently replace the main plane by another source.
    updated = {**state,'labels':labels,'feasible':feasible,'atom_color_offsets':colors,'source_rejections':excluded}
    np.savez_compressed(args.output/'regions_and_decisions.npz',**updated)
    config = {**parent['config'],'source_policy':'locked_atomic'}
    report = {**parent,'fingerprint':signature,'config':config,
        'scope':'shared primary plus geometrically complete compatible secondary sources',
        'support_completions':fills,
        'complete_predicted_text_regions':int((state['is_predicted_text']&(labels>0)).sum()),
        'artifacts':{'regions_and_decisions.npz':hash_file(args.output/'regions_and_decisions.npz')}}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Completed atomic source holes: {len(fills)}',flush=True)


if __name__ == '__main__':
    main()
