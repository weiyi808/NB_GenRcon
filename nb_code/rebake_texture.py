"""Native-resolution rebake with exact revalidation and atomic source rejection."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from nb_code.run_joint_texture_v2 import _sample, calibration_identity
from nb_code.texture_projection.cameras import load_camera_bundle, project_world_points
from nb_code.texture_reliability.visibility import ExactVisibility, REASON_NAMES, OUTSIDE
from nb_code.texture_reliability.surface_v2 import build_surfaces
from nb_code.texture_reliability.evidence import apply_offsets
from nb_code.texture_reliability.joint_v2 import solve_joint
from nb_code.texture_reliability.anchors import solve_surface_anchors
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


def rejected_pairs(atom_ids,labels,valid):
    return [(int(atom),int(labels[atom])) for atom in np.unique(np.asarray(atom_ids)[~valid])]


def rebake(args):
    import trimesh
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    from nb_code.texture_projection.atlas_baker import rasterize_uv_atlas, export_textured_part_glb, pad_texture_gutters
    parent = json.loads((args.experiment/'report.json').read_text())
    base_dir = Path(parent['base'])
    base = json.loads((base_dir/'report.json').read_text())
    with np.load(args.experiment/'regions_and_decisions.npz',allow_pickle=False) as archive:
        state = {k:archive[k] for k in archive.files}
    signature = fingerprint({'parent':hash_file(args.experiment/'report.json'),'size':args.size,
        'gutter':args.gutter,'code':hash_file(__file__)})
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():
        old = json.loads((args.output/'report.json').read_text())
        if old.get('fingerprint')!=signature or any(hash_file(args.output/k)!=v for k,v in old['artifacts'].items()):
            raise ValueError('rebake changed; use a new output directory')
        print(f'Reuse verified rebake: {args.output}')
        return
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    camera_map = {c.index:c for c in bundle.cameras}
    cameras = [camera_map[int(i)] for i in state['camera_ids']]
    if calibration_identity(cameras)!=base['inputs']['cameras'] or hash_file(args.scene_dir/'scene.glb')!=base['inputs']['mesh']:
        raise ValueError('rebake input identity mismatch')
    if hash_file(args.scene_dir/'chunk_transforms.json')!=base['inputs']['transforms']:
        raise ValueError('rebake world/chunk transform changed')
    for c in cameras:
        if hash_file(c.image_path)!=base['inputs']['images'][str(c.index)]:
            raise ValueError('rebake source photo mismatch')
    scene = load_glb_scene(args.scene_dir/'scene.glb')
    part = next(p for p in scene.parts if p.name==base['config']['part'])
    vertices = glb_zup_to_original_world(np.array(part.vertices_world,np.float32))
    faces = np.array(part.faces,np.int32)
    all_vertices = np.empty((scene.vertex_count,3),np.float32)
    all_faces = np.empty((scene.face_count,3),np.int32)
    for p in scene.parts:
        all_vertices[p.vertex_offset:p.vertex_offset+p.vertex_count] = glb_zup_to_original_world(np.array(p.vertices_world,np.float32))
        all_faces[p.face_offset:p.face_offset+p.face_count] = p.faces+p.vertex_offset
    rays = ExactVisibility(all_vertices,all_faces)
    points_file = args.scene_dir/'clean_points.ply'
    points = np.asarray(trimesh.load(points_file,process=False).vertices,np.float32) if points_file.exists() else None
    if points is not None and base['config']['points_frame']=='glb-zup':
        points = glb_zup_to_original_world(points)
    surfaces = build_surfaces(vertices,faces,points)
    raster = rasterize_uv_atlas(np.array(part.uv,np.float32),faces,vertices,(args.size,args.size))
    coverage = raster.face_ids>=0
    take = np.flatnonzero(coverage)
    sample_faces = raster.face_ids.ravel()[take]
    positive = surfaces.face_area[sample_faces]>0
    take,sample_faces = take[positive],sample_faces[positive]
    positions = raster.positions_world.reshape(-1,3)[take]
    atom_ids = state['face_atom'][sample_faces]
    surface_ids = surfaces.face_surface[sample_faces]
    feasible = state['feasible'].copy()
    labels = state['labels'].copy()
    prior = np.asarray(part.base_color.convert('RGBA').resize((args.size,args.size),Image.Resampling.LANCZOS)).copy()
    rounds = []
    for iteration in range(args.max_rounds):
        atlas = prior.copy()
        bad_pairs,counts = [],{}
        valid_support = np.zeros(len(take),bool)
        for label in np.unique(labels[labels>0]):
            selected = labels[atom_ids]==label
            indices = np.flatnonzero(selected)
            c = camera_map[int(state['camera_ids'][label-1])]
            uv,depth = project_world_points(positions[indices],c,bundle.world_to_chunk0)
            inside = (depth>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<c.width-1)&(uv[:,1]<c.height-1)
            pose = c.extrinsics_c0@bundle.world_to_chunk0
            origin = np.linalg.solve(pose[:3,:3],-pose[:3,3])
            result = rays.classify(positions[indices][inside],origin,base['config']['depth_rtol'])
            reason = np.full(len(indices),OUTSIDE,np.uint8)
            reason[inside] = result['reason']
            valid = np.zeros(len(indices),bool)
            valid[inside] = result['visible']
            bad_pairs.extend(rejected_pairs(atom_ids[indices],labels,valid))
            counts[str(c.index)] = {name:int((reason==i).sum()) for i,name in enumerate(REASON_NAMES)}
            with Image.open(c.image_path) as image:
                colors = _sample(np.asarray(image.convert('RGB')),uv)
            color_offsets = np.asarray(parent['surface_color_offsets'][str(c.index)],np.float32)
            colors = apply_offsets(colors,surface_ids[indices],color_offsets)
            if 'atom_color_offsets' in state:
                colors = np.clip(colors.astype(np.int32)+state['atom_color_offsets'][atom_ids[indices]],0,255).astype(np.uint8)
            atlas.reshape(-1,4)[take[indices],:3] = colors
            valid_support[indices] = valid
        rounds.append({'iteration':iteration,'rejected_pairs':bad_pairs,'visibility':counts})
        print(f'rebake {args.size} round {iteration}: selected={valid_support.sum()}, rejected atomic sources={len(bad_pairs)}',flush=True)
        if not bad_pairs:
            break
        for atom,label in bad_pairs:
            feasible[atom,label] = False
        labels = (solve_surface_anchors(state['unary'],state['edges'],state['edge_weights'],feasible,state['atom_surface']).labels
            if parent['config'].get('source_policy')=='surface'
            else solve_joint(state['unary'],state['edges'],state['edge_weights'],feasible).labels)
    else:
        raise RuntimeError('native sampled-core revalidation did not converge; no result promoted')
    Image.fromarray(prior).save(args.output/'original_working.png')
    Image.fromarray(atlas).save(args.output/'joint_atlas_raw.png')
    atlas,filled = pad_texture_gutters(atlas,coverage,args.gutter,return_fill_mask=True)
    Image.fromarray(atlas).save(args.output/'joint_atlas.png')
    Image.fromarray(filled.astype(np.uint8)*255).save(args.output/'gutter_fill.png')
    mask = np.zeros((args.size,args.size),np.uint8)
    mask.ravel()[take] = valid_support*255
    Image.fromarray(mask).save(args.output/'replacement_support.png')
    # Audit stores native sample mapping and labels for same-label direct rendering.
    np.savez_compressed(args.output/'regions_and_decisions.npz',**{**state,'labels':labels,'feasible':feasible,
        'sample_offsets':take,'sample_atoms':atom_ids})
    export_textured_part_glb(args.output/f'{part.name}_native.glb',[part],atlas)
    files = ['original_working.png','joint_atlas_raw.png','joint_atlas.png','replacement_support.png',
             'gutter_fill.png','regions_and_decisions.npz',f'{part.name}_native.glb']
    text = state.get('is_predicted_text',np.zeros(len(labels),bool))
    report = {'fingerprint':signature,'scope':'native sampled-core revalidated development rebake',
        'parent':str(args.experiment),'size':args.size,'gutter':args.gutter,'rounds':rounds,
        'complete_predicted_text_regions':int((text&(labels>0)).sum()),'predicted_text_regions':int(text.sum()),
        'replacement_pixel_fraction':float(valid_support.mean()),'network_training_allowed':False,
        'limitations':['Center-ray visibility only, not calibrated image pose uncertainty',
            'Gutters are UV dilation, not new observed evidence; continuous sampling remains audited separately'],
        'artifacts':{name:hash_file(args.output/name) for name in files}}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['complete_predicted_text_regions','predicted_text_regions','replacement_pixel_fraction']},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--size',type=int,default=4096)
    parser.add_argument('--gutter',type=int,default=16)
    parser.add_argument('--max-rounds',type=int,default=60)
    rebake(parser.parse_args())
