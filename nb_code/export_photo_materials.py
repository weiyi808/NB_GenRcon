"""Geometry-preserving disjoint photo materials, with exact-ray and UV guards."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from nb_code.texture_projection.cameras import load_camera_bundle, project_world_points
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint
from nb_code.texture_reliability.photo_uv import cropped_uv, check_photo_faces, material_groups, offset_rgb, require_unchanged_sources
from nb_code.texture_reliability.visibility import ExactVisibility
from nb_code.run_joint_texture_v2 import calibration_identity
from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv
from nb_code.texture_reliability.artifact_integrity import verify_artifacts


def expand_rejected_sources(rejections,state,cameras,world,faces,world_to_chunk0,rays,rtol,max_error):
    if not rejections or 'feasible' not in state:
        return rejections
    feasible = state['feasible']
    if feasible.dtype!=bool or feasible.shape!=(len(state['labels']),len(state['camera_ids'])+1):
        raise ValueError('all-observed lookahead requires matched atom/camera feasibility')
    rejected = {(int(p['atom']),int(p['label'])) for p in rejections}
    blocked = np.zeros_like(feasible)
    for atom,label in rejected:
        blocked[atom,label] = True
    affected = np.flatnonzero(np.isin(state['face_atom'],[a for a,_ in rejected]))
    # Geometry and visibility are independent of the selected photo materials.
    # Check only failed atoms, with the same guard, while the full scene is resident.
    for label,camera_id in enumerate(state['camera_ids'],1):
        atoms = state['face_atom'][affected]
        ids = affected[feasible[atoms,label]&~blocked[atoms,label]]
        if not len(ids):
            continue
        c = cameras[int(camera_id)]
        pose = c.extrinsics_c0@world_to_chunk0
        k = np.diag([c.width,c.height,1.])@c.intrinsics_norm
        for start in range(0,len(ids),30000):
            current = ids[start:start+30000]
            good,_ = check_photo_faces(world[faces[current]],pose,k,c.width,c.height,rays,rtol,max_error)
            for atom in np.unique(state['face_atom'][current[~good]]):
                rejected.add((int(atom),label))
                blocked[int(atom),label] = True
    return [{'atom':a,'label':label} for a,label in sorted(rejected)]


def export(args):
    selection = json.loads((args.selection/'report.json').read_text())
    verify_artifacts(args.selection,selection)
    base = json.loads((Path(selection['base'])/'report.json').read_text())
    with np.load(args.selection/'regions_and_decisions.npz',allow_pickle=False) as archive:
        state = {k:archive[k] for k in archive.files}
    if any(np.any(np.asarray(v)!=0) for v in selection.get('surface_color_offsets',{}).values()):
        raise ValueError('photo export requires zero surface offsets; atomic offsets are supported')
    if hash_file(args.scene_dir/'scene.glb')!=base['inputs']['mesh']:
        raise ValueError('input geometry changed')
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    cameras = {c.index:c for c in bundle.cameras}
    if calibration_identity([cameras[int(i)] for i in state['camera_ids']])!=base['inputs']['cameras']:
        raise ValueError('photo camera calibration changed')
    if hash_file(args.scene_dir/'chunk_transforms.json')!=base['inputs']['transforms']:
        raise ValueError('photo world/chunk transform changed')
    for identity in state['camera_ids']:
        camera = cameras[int(identity)]
        if hash_file(camera.image_path)!=base['inputs']['images'][str(camera.index)]:
            raise ValueError('photo changed')
    signature = fingerprint({'selection':hash_file(args.selection/'report.json'),
        'require_all_sources':getattr(args,'require_all_sources',False),
        'state':hash_file(args.selection/'regions_and_decisions.npz'),'max_error':args.max_pixel_error,'code':hash_file(__file__),
        'helpers':{name:hash_file(Path(__file__).parent/'texture_reliability'/name) for name in ['photo_uv.py','aux_uv.py','visibility.py','artifact_integrity.py']}})
    args.output.mkdir(parents=True,exist_ok=True)
    final = args.output/f'{base["config"]["part"]}_photo_native.glb'
    if (args.output/'report.json').exists():
        old = json.loads((args.output/'report.json').read_text())
        if old['fingerprint']!=signature:
            raise ValueError('photo export changed; choose a fresh output')
        verify_artifacts(args.output,old)
        if old.get('deferred_export'):
            print(f'Reuse verified source-validation-only round: {args.output}')
            return
        if hash_file(final)!=old['glb_sha256']:
            raise ValueError('photo export changed; choose a fresh output')
        print(f'Reuse verified photo materials: {final}')
        return
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    scene = load_glb_scene(args.scene_dir/'scene.glb')
    part = next(p for p in scene.parts if p.name==base['config']['part'])
    world = glb_zup_to_original_world(np.array(part.vertices_world,np.float32))
    faces = np.array(part.faces,np.int32)
    vertices_all = np.empty((scene.vertex_count,3),np.float32)
    faces_all = np.empty((scene.face_count,3),np.int32)
    for p in scene.parts:
        vertices_all[p.vertex_offset:p.vertex_offset+p.vertex_count] = glb_zup_to_original_world(np.array(p.vertices_world,np.float32))
        faces_all[p.face_offset:p.face_offset+p.face_count] = p.faces+p.vertex_offset
    rays = ExactVisibility(vertices_all,faces_all)
    labels = state['labels'].copy()
    rejections,errors = [],[]
    for label in np.unique(labels[labels>0]):
        c = cameras[int(state['camera_ids'][label-1])]
        pose = c.extrinsics_c0@bundle.world_to_chunk0
        intrinsics = np.diag([c.width,c.height,1.])@c.intrinsics_norm
        face_ids = np.flatnonzero(labels[state['face_atom']]==label)
        for start in range(0,len(face_ids),30000):
            ids = face_ids[start:start+30000]
            triangles = world[faces[ids]]
            good,error = check_photo_faces(triangles,pose,intrinsics,c.width,c.height,rays,
                base['config']['depth_rtol'],args.max_pixel_error)
            bad_atoms = np.unique(state['face_atom'][ids[~good]])
            for atom in bad_atoms:
                rejections.append({'atom':int(atom),'label':int(label)})
            labels[bad_atoms] = 0
            if good.any():
                errors.append(error[good])
    if getattr(args,'require_all_sources',False):
        require_unchanged_sources(state['labels'],labels)
    if rejections and selection.get('config',{}).get('method')=='all-observed-atom-best-quality-v1':
        rejections = expand_rejected_sources(rejections,state,cameras,world,faces,bundle.world_to_chunk0,
            rays,base['config']['depth_rtol'],args.max_pixel_error)
        # This controller retries rejected sources before consuming any GLB.
        # Preserve all validation work, but package materials only on convergence.
        np.savez_compressed(args.output/'decisions.npz',face_labels=labels[state['face_atom']],
            atom_labels=labels,face_atom=state['face_atom'],camera_ids=state['camera_ids'])
        report = {'fingerprint':signature,'deferred_export':True,
            'source_validation_strategy':'same guards; all feasible alternatives for failed atoms checked in one scene load',
            'scope':'source-validation-only retry; no final GLB or material partition exported',
            'faces':len(faces),'projected_faces':int((labels[state['face_atom']]>0).sum()),
            'rejected_atomic_sources':rejections,'selection':str(args.selection),
            'network_training_allowed':False,
            'artifacts':{'decisions.npz':hash_file(args.output/'decisions.npz')}}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:report[k] for k in ['deferred_export','faces','projected_faces']},indent=2))
        return
    exported = trimesh.Scene()
    maps,source_info,auxiliary_uv = {},{},{}
    for key,ids in material_groups(labels,state['face_atom'],state.get('atom_color_offsets')).items():
        label,*shift = key
        if not len(ids):
            continue
        source_faces = faces[ids]
        unique,inverse = np.unique(source_faces,return_inverse=True)
        material = part.material.copy()
        if label==0:
            uv = np.asarray(part.uv)[unique].copy()
            image = part.base_color.convert('RGBA')
            name = f'{part.name}_prior'
        else:
            c = cameras[int(state['camera_ids'][label-1])]
            pixels,depth = project_world_points(world[unique],c,bundle.world_to_chunk0)
            if (depth<=0).any() or not np.isfinite(pixels).all():
                raise RuntimeError('nonfinite photo UV after source rejection')
            box = (max(0,int(np.floor(pixels[:,0].min()))-2),max(0,int(np.floor(pixels[:,1].min()))-2),
                min(c.width,int(np.ceil(pixels[:,0].max()))+3),min(c.height,int(np.ceil(pixels[:,1].max()))+3))
            with Image.open(c.image_path) as photo:
                image = photo.convert('RGB').crop(box)
            image = Image.fromarray(offset_rgb(image,shift))
            uv = cropped_uv(pixels,box)
            name = f'{part.name}_camera{c.index:03d}'
            if any(shift):
                name += '_rgb_'+'_'.join(str(v) for v in shift)
            auxiliary_uv[name] = np.asarray(part.uv)[unique].copy()
            source_info[name] = {'camera_index':c.index,'crop':box,'image_size':image.size,'rgb_offset':shift}
        material.baseColorTexture = image
        material.name = name
        mesh = trimesh.Trimesh(vertices=np.asarray(part.vertices_world)[unique],faces=inverse.reshape(-1,3),
            vertex_normals=np.asarray(part.normals_world)[unique],process=False,validate=False)
        mesh.visual = TextureVisuals(uv=uv,material=material)
        exported.add_geometry(mesh,geom_name=name,node_name=name)
        maps[name] = ids
        image.save(args.output/f'{name}.png')
    np.savez_compressed(args.output/'face_partition.npz',**maps)
    temporary = final.with_suffix('.partial.glb')
    exported.export(temporary,file_type='glb')
    attach_auxiliary_uv(temporary,auxiliary_uv)
    loaded = trimesh.load(temporary,force='scene',process=False)
    seen = []
    for name,ids in maps.items():
        mesh = loaded.geometry[name]
        if len(mesh.faces)!=len(ids):
            raise RuntimeError('photo material face count changed')
        for start in range(0,len(ids),50000):
            expected = np.asarray(part.vertices_world)[faces[ids[start:start+50000]]]
            actual = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[start:start+50000]]
            if not np.allclose(actual,expected,atol=1e-6,rtol=0):
                raise RuntimeError('photo material changed geometry')
        seen.append(ids)
    if not np.array_equal(np.sort(np.concatenate(seen)),np.arange(len(faces))):
        raise RuntimeError('photo material partition duplicated or lost faces')
    temporary.replace(final)
    np.savez_compressed(args.output/'decisions.npz',face_labels=labels[state['face_atom']],atom_labels=labels,
        face_atom=state['face_atom'],camera_ids=state['camera_ids'],
        atom_color_offsets=state.get('atom_color_offsets',np.zeros((len(labels),3),np.int16)))
    values = np.concatenate(errors) if errors else np.zeros(1)
    report = {'fingerprint':signature,'scope':'photo-native development texture with geometry roundtrip checks',
        'selection':str(args.selection),'geometry_preserved':True,'uv_preserved':False,
        'faces':len(faces),'material_partition_disjoint':True,'materials':source_info,
        'auxiliary_material_uv_preserved':True,
        'require_all_sources':getattr(args,'require_all_sources',False),
        'rejected_atomic_sources':rejections,'max_affine_error_pixels':float(values.max()),
        'p95_affine_error_pixels':float(np.quantile(values,.95)),
        'projected_faces':int((labels[state['face_atom']]>0).sum()),
        'complete_predicted_text_regions':int((state.get('is_predicted_text',np.zeros(len(labels),bool))&(labels>0)).sum()),
        'network_training_allowed':False,'glb_sha256':hash_file(final),
        'artifacts':{name:hash_file(args.output/name) for name in [final.name,'face_partition.npz','decisions.npz',
            *[f'{name}.png' for name in maps]]},
        'limitations':['Four interior rays per face do not prove continuous visibility or correct input poses',
            'Affine photo UV error is sampled at centroid/edge midpoints, not a global mathematical bound']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['faces','projected_faces','complete_predicted_text_regions','p95_affine_error_pixels','max_affine_error_pixels']},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-pixel-error',type=float,default=.25)
    parser.add_argument('--require-all-sources',action='store_true',help='Fail instead of silently retaining prior if a selected source is rejected')
    export(parser.parse_args())
