"""Coordinate immutable per-chunk selections by adjacent physical plane anchors."""
import argparse
import json
from pathlib import Path

import numpy as np
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint
from nb_code.texture_reliability.planes import group_planes
from nb_code.texture_reliability.anchors import solve_surface_anchors, integrity_unary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--parts',nargs='+',required=True)
    parser.add_argument('--output-name',default='global_selection')
    parser.add_argument('--integrity-cost',type=float,default=0.)
    args = parser.parse_args()
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    scene = load_glb_scene(args.scene_dir/'scene.glb')
    parts = {p.name:p for p in scene.parts}
    records,states,reports,component_maps = [],{}, {},{}
    node_offsets,unaries,feasibilities,all_edges,all_weights,component_ids = {},[],[],[],[],[]
    next_node = 0
    for name in args.parts:
        directory = args.root/name/'selection'
        reports[name] = json.loads((directory/'report.json').read_text())
        with np.load(directory/'regions_and_decisions.npz',allow_pickle=False) as archive:
            state = {k:archive[k] for k in archive.files}
        states[name] = state
        if args.integrity_cost:
            active = np.isin(state['atom_surface'],np.unique(state['atom_surface'][state['is_predicted_text']]))
            mass = state['atom_area']/max(float(state['atom_area'].sum()),1e-12)
            state['unary'] = integrity_unary(state['unary'],active,mass,state['feasible'],args.integrity_cost)
        if name!=args.parts[0] and not np.array_equal(state['camera_ids'],states[args.parts[0]]['camera_ids']):
            raise ValueError('camera label order differs across parts')
        p = parts[name]
        vertices = glb_zup_to_original_world(np.asarray(p.vertices_world,np.float32))
        faces = np.asarray(p.faces,np.int32)
        centers = vertices[faces].mean(1).astype(np.float64)
        vectors = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
        area = np.linalg.norm(vectors,axis=1)*.5
        face_surface = state['atom_surface'][state['face_atom']]
        mapping = {}
        for surface in np.unique(state['atom_surface']):
            ids = np.flatnonzero((face_surface==surface)&(area>0))
            planar = False
            normal,offset,low,high = np.array([0.,0.,1.]),0.,np.zeros(3),np.zeros(3)
            if len(ids)>=3:
                samples,weights = centers[ids],area[ids]
                mean = np.average(samples,axis=0,weights=weights)
                centered = samples-mean
                covariance = (centered*weights[:,None]).T@centered/weights.sum()
                values,vectors = np.linalg.eigh(covariance)
                normal = vectors[:,0]
                offset = float(normal@mean)
                low,high = samples.min(0),samples.max(0)
                planar = bool(weights.sum()>=.1 and values[1]>1e-10 and values[0]<.01*values[1])
            mapping[int(surface)] = len(records)
            records.append({'part':name,'surface':int(surface),'normal':normal.tolist(),
                'offset':offset,'low':low.tolist(),'high':high.tolist(),'planar':planar})
        component_maps[name] = mapping
        ids = np.array([mapping[int(s)] for s in state['atom_surface']],np.int32)
        component_ids.append(ids)
        # Restore comparable world-area weighting before combining chunk losses.
        scale = max(float(state['atom_area'].sum()),1e-12)
        unaries.append(state['unary']*scale)
        feasibilities.append(state['feasible'])
        all_edges.append(state['edges']+next_node)
        all_weights.append(state['edge_weights']*scale)
        node_offsets[name] = next_node
        next_node += len(ids)
    groups = group_planes(records)
    surfaces = groups[np.concatenate(component_ids)]
    unary,feasible = np.concatenate(unaries),np.concatenate(feasibilities)
    edges,weights = np.concatenate(all_edges),np.concatenate(all_weights)
    solved = solve_surface_anchors(unary,edges,weights,feasible,surfaces)
    summary = {'scope':'development cross-chunk planar source association, no geometry welding',
        'groups':[],'part_outputs':{},'network_training_allowed':False}
    for group in np.unique(groups):
        members = [records[i] for i in np.flatnonzero(groups==group)]
        if len({m['part'] for m in members})>1:
            used = np.unique(solved.labels[surfaces==group])
            summary['groups'].append({'group':int(group),'members':members,'camera_labels':used[used>0].tolist(),
                'camera_indices':[int(states[args.parts[0]]['camera_ids'][label-1]) for label in used[used>0]]})
    for name in args.parts:
        state = states[name]
        start = node_offsets[name]
        labels = solved.labels[start:start+len(state['labels'])]
        allowed = state['feasible'].copy()
        local_surfaces = surfaces[start:start+len(labels)]
        for group in np.unique(local_surfaces):
            # Freeze the shared source for subsequent native validation. A failed
            # atom falls back to prior, not to an inconsistent camera per chunk.
            active = local_surfaces==group
            chosen = np.unique(solved.labels[surfaces==group])
            chosen = chosen[chosen>0]
            allowed[active,1:] = False
            if len(chosen):
                allowed[active,chosen[0]] = state['feasible'][active,chosen[0]]
        directory = args.root/name/args.output_name
        signature = fingerprint({'parent':hash_file(args.root/name/'selection'/'report.json'),
            'labels':labels.tolist(),'allowed':hash_file(args.root/name/'selection'/'regions_and_decisions.npz'),
            'integrity_cost':args.integrity_cost,'grouping_code':hash_file(__file__),
            'planes_code':hash_file(Path(__file__).parent/'texture_reliability'/'planes.py'),
            'anchor_code':hash_file(Path(__file__).parent/'texture_reliability'/'anchors.py')})
        directory.mkdir(exist_ok=True)
        summary['part_outputs'][name] = str(directory)
        if (directory/'report.json').exists():
            if json.loads((directory/'report.json').read_text())['fingerprint']!=signature:
                raise ValueError('plane reconciliation changed; choose new root')
            continue
        np.savez_compressed(directory/'regions_and_decisions.npz',**{**state,'labels':labels,'feasible':allowed,
            'atom_surface':local_surfaces})
        report = {**reports[name],'fingerprint':signature,'scope':'cross-chunk source coordinated development selection',
            'anchors_locked':True,'artifacts':{'regions_and_decisions.npz':hash_file(directory/'regions_and_decisions.npz')}}
        for key in ('replacement_sampled_area','predicted_text_area_replaced','non_detail_area_replaced'):
            report.pop(key,None)
        text = state['is_predicted_text']
        report['complete_predicted_text_regions'] = int((text&(labels>0)).sum())
        report['integrity_cost'] = args.integrity_cost
        (directory/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.root/f'plane_reconciliation_{args.output_name}.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Cross-chunk associated plane groups: {len(summary["groups"])}',flush=True)


if __name__ == '__main__':
    main()
