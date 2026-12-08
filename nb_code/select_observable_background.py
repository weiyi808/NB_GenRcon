"""CPU-only primary-visible background domain pilot; text and existing photos frozen."""
import argparse
import json
from pathlib import Path

import numpy as np

from nb_code.run_joint_texture_v2 import calibration_identity
from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_projection.glb_io import load_glb_scene
from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
from nb_code.texture_reliability.protocol_v2 import fingerprint,hash_file
from nb_code.texture_reliability.surface_v2 import build_surfaces
from nb_code.texture_reliability.visibility import ExactVisibility
from nb_code.texture_reliability.photo_uv import check_photo_faces
from nb_code.texture_reliability.observable_domain import replace_background_domain


def load_arrays(directory,name='regions_and_decisions.npz'):
    with np.load(directory/name,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def select(args):
    partition_report = json.loads((args.partition/'report.json').read_text())
    base_dir = Path(partition_report['base'])
    base = json.loads((base_dir/'report.json').read_text())
    for name,digest in partition_report['artifacts'].items():
        if hash_file(args.partition/name)!=digest:
            raise ValueError('typed partition artifact changed')
    reference_report = json.loads((args.reference_export/'report.json').read_text())
    reference_dir = Path(reference_report['selection'])
    reference_selection_report = json.loads((reference_dir/'report.json').read_text())
    if any(hash_file(reference_dir/name)!=digest for name,digest in reference_selection_report['artifacts'].items()):
        raise ValueError('reference selection artifact changed')
    reference_base = json.loads((Path(reference_selection_report['base'])/'report.json').read_text())
    for key in ('mesh','cameras','transforms','images','points'):
        if reference_base['inputs'].get(key)!=base['inputs'].get(key):
            raise ValueError(f'reference/partition input differs: {key}')
    part_name = base['config']['part']
    if hash_file(args.reference_export/f'{part_name}_photo_native.glb')!=reference_report['glb_sha256']:
        raise ValueError('reference GLB digest mismatch')
    reference_parent = load_arrays(reference_dir)
    reference = load_arrays(args.reference_export,'decisions.npz')
    requested = reference_parent['labels'].copy()
    for pair in reference_report['rejected_atomic_sources']:
        requested[pair['atom']] = 0
    if not np.array_equal(requested,reference['atom_labels']) or not np.array_equal(reference_parent['face_atom'],reference['face_atom']):
        raise ValueError('reference attribution disagrees with validated export')
    old_offsets = reference_parent.get('atom_color_offsets',np.zeros((len(requested),3),np.int16))
    if not np.array_equal(old_offsets,reference['atom_color_offsets']):
        raise ValueError('reference RGB attribution differs')
    if any(np.any(np.asarray(v)!=0) for v in reference_selection_report.get('surface_color_offsets',{}).values()):
        raise ValueError('reference surface-wide color transforms are unsupported')
    state = load_arrays(args.partition)
    if 'is_text_proposal' not in state:
        raise ValueError('typed input-text ownership is required')
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    cameras = {c.index:c for c in bundle.cameras}
    camera_ids = state['camera_ids']
    if not np.array_equal(camera_ids,reference['camera_ids']) or calibration_identity([cameras[int(i)] for i in camera_ids])!=base['inputs']['cameras']:
        raise ValueError('camera identity/order differs')
    if hash_file(args.scene_dir/'scene.glb')!=base['inputs']['mesh'] or hash_file(args.scene_dir/'chunk_transforms.json')!=base['inputs']['transforms']:
        raise ValueError('scene geometry/transform differs')
    for identity in camera_ids:
        if hash_file(cameras[int(identity)].image_path)!=base['inputs']['images'][str(identity)]:
            raise ValueError('input photograph differs')
    points_path = args.scene_dir/'clean_points.ply'
    if base['inputs'].get('points') and hash_file(points_path)!=base['inputs']['points']:
        raise ValueError('point hints differ')
    config = {'version':'primary-visible-background-v1','surfaces':sorted(args.surfaces),
        'max_pixel_error':args.max_pixel_error,'depth_rtol':base['config']['depth_rtol']}
    code = [Path(__file__),*[Path(__file__).parent/'texture_reliability'/n for n in
        ('photo_uv.py','observable_domain.py','visibility.py','surface_v2.py')]]
    signature = fingerprint({'partition':hash_file(args.partition/'report.json'),
        'reference':hash_file(args.reference_export/'report.json'),'reference_decisions':hash_file(args.reference_export/'decisions.npz'),
        'config':config,'code':{p.name:hash_file(p) for p in code}})
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():
        old = json.loads((args.output/'report.json').read_text())
        if old['fingerprint']!=signature or any(hash_file(args.output/k)!=v for k,v in old['artifacts'].items()):
            raise ValueError('observable domain changed; use fresh output')
        print(f'Reuse verified face-domain selection: {args.output}',flush=True)
        return
    scene = load_glb_scene(args.scene_dir/'scene.glb')
    part = next(p for p in scene.parts if p.name==part_name)
    world = glb_zup_to_original_world(np.array(part.vertices_world,np.float32))
    faces = np.array(part.faces,np.int32)
    if reference['face_atom'].shape!=(len(faces),) or state['face_atom'].shape!=(len(faces),):
        raise ValueError('original face count differs')
    if reference_report.get('geometry_preserved') is not True or reference_report['faces']!=len(faces):
        raise ValueError('reference geometry preservation was not verified')
    points = None
    if base['inputs'].get('points'):
        import trimesh
        points = np.asarray(trimesh.load(points_path,process=False).vertices,np.float32)
        if base['config']['points_frame']=='glb-zup':
            points = glb_zup_to_original_world(points)
    graph = build_surfaces(world,faces,points)
    face_surface = state['atom_surface'][state['face_atom']]
    if not np.array_equal(face_surface,graph.face_surface):
        raise ValueError('physical surface identity differs')
    if not set(args.surfaces)<=set(np.unique(face_surface)):
        raise ValueError('unknown requested physical surface')
    protected = state['is_text_proposal'][state['face_atom']].astype(bool)
    before = reference['atom_labels'][reference['face_atom']]
    primary = np.zeros(len(faces),np.int32)
    eligible = np.zeros(len(faces),bool)
    decisions = []
    vertices_all = np.empty((scene.vertex_count,3),np.float32)
    faces_all = np.empty((scene.face_count,3),np.int32)
    for p in scene.parts:
        vertices_all[p.vertex_offset:p.vertex_offset+p.vertex_count] = glb_zup_to_original_world(np.array(p.vertices_world,np.float32))
        faces_all[p.face_offset:p.face_offset+p.face_count] = p.faces+p.vertex_offset
    rays = ExactVisibility(vertices_all,faces_all)
    for surface in sorted(args.surfaces):
        scope = face_surface==surface
        mass = np.bincount(before[scope],weights=graph.face_area[scope],minlength=len(camera_ids)+1)
        mass[0] = 0
        if mass.max()<=0:
            decisions.append({'surface':surface,'status':'no_reference_primary_preserved'})
            continue
        label = int(mass.argmax())
        c = cameras[int(camera_ids[label-1])]
        primary[scope] = label
        work = np.flatnonzero(scope&~protected&(before==0)&(graph.face_area>0))
        pose = c.extrinsics_c0@bundle.world_to_chunk0
        intrinsics = np.diag([c.width,c.height,1.])@c.intrinsics_norm
        for start in range(0,len(work),args.batch_size):
            ids = work[start:start+args.batch_size]
            good,_ = check_photo_faces(world[faces[ids]],pose,intrinsics,c.width,c.height,rays,
                base['config']['depth_rtol'],args.max_pixel_error)
            eligible[ids] = good
        row = {'surface':surface,'camera':c.index,'checked_fallback_faces':len(work),
            'accepted_faces':int(eligible[scope].sum()),'protected_text_faces':int((scope&protected).sum())}
        decisions.append(row)
        print(json.dumps(row),flush=True)
    updated = replace_background_domain(graph.adjacency,reference['face_atom'],reference['atom_labels'],
        reference['atom_color_offsets'],eligible,protected,primary)
    face_atom = updated['face_atom']
    region_count = len(updated['labels'])
    first = np.full(region_count,len(faces),np.int64)
    np.minimum.at(first,face_atom,np.arange(len(faces)))
    predicted = np.zeros(region_count,bool)
    np.logical_or.at(predicted,face_atom,state['is_predicted_text'][state['face_atom']])
    atom_surface = face_surface[first]
    if not np.array_equal(atom_surface[face_atom],face_surface):
        raise ValueError('domain grouping crossed a physical surface')
    np.savez_compressed(args.output/'regions_and_decisions.npz',face_atom=face_atom,labels=updated['labels'],
        atom_color_offsets=updated['atom_color_offsets'],camera_ids=camera_ids,is_predicted_text=predicted,
        atom_surface=atom_surface,atom_area=np.bincount(face_atom,weights=graph.face_area,minlength=region_count),
        face_protected_text=protected,changed_faces=updated['changed_mask'],reference_face_labels=before)
    report = {'fingerprint':signature,'base':str(base_dir.resolve()),'config':config,
        'scope':'development background-only primary-visible face-domain selection; no GT used',
        'sample_domain':'face_interiors_not_legacy_uv_core','partition':str(args.partition),'reference_export':str(args.reference_export),
        'surface_color_offsets':{},'surface_decisions':decisions,'changed_faces':updated['changed_faces'],
        'protected_text_face_source_changes':0,'existing_photo_face_source_changes':0,'network_training_allowed':False,
        'limitations':['Background-only: protected text sources frozen, text observability not solved',
            'Four interior rays do not establish continuous visibility or pose robustness',
            'Physical surface IDs are input geometry components, not evaluation surface GT',
            'Use strict photo export, not the legacy UV-cache finalization pipeline'],
        'artifacts':{'regions_and_decisions.npz':hash_file(args.output/'regions_and_decisions.npz')}}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--partition',type=Path,required=True)
    parser.add_argument('--reference-export',type=Path,required=True)
    parser.add_argument('--surfaces',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-pixel-error',type=float,default=.25)
    parser.add_argument('--batch-size',type=int,default=30000)
    arguments = parser.parse_args()
    if arguments.batch_size<=0 or not np.isfinite(arguments.max_pixel_error) or arguments.max_pixel_error<0 or len(set(arguments.surfaces))!=len(arguments.surfaces):
        parser.error('positive batch, unique surfaces, finite nonnegative error guard required')
    select(arguments)
