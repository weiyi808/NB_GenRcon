"""S0-S2 development experiment: full-scene visibility and atomic prior/camera labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from nb_code.texture_projection.cameras import load_camera_bundle, filter_camera_bundle, project_world_points
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint, freeze_protocol, audit_protocol
from nb_code.texture_reliability.surface_v2 import build_surfaces
from nb_code.texture_reliability.details_v2 import DetailProposal, partition_atoms
from nb_code.texture_reliability.projection_v2 import depth_compatible, detection_label_image, proposal_face_ids, complete_surface_proposals
from nb_code.texture_reliability.candidates_v2 import save_candidate_cache, load_candidate_cache, aggregate_candidates, compose_atomic
from nb_code.texture_reliability.joint_v2 import solve_joint
from nb_code.texture_reliability.visibility import ExactVisibility, OUTSIDE, REASON_NAMES


def _write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def _geometry_digest(part):
    digest = hashlib.sha256()
    for array in (part.vertices_world,part.faces,part.uv):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _original_atlas(part,size):
    with part.base_color.convert('RGBA') as image:
        return np.asarray(image.resize((size,size),Image.Resampling.LANCZOS)).copy()


def _sample(rgb,uv):
    result = np.empty((len(uv),)+rgb.shape[2:],dtype=rgb.dtype)
    for start in range(0,len(uv),16000):
        stop = min(start+16000,len(uv))
        result[start:stop] = cv2.remap(rgb,uv[start:stop,0].astype(np.float32)[None],
            uv[start:stop,1].astype(np.float32)[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[0]
    return result


def calibration_identity(cameras):
    return fingerprint([{'id':c.index,'intrinsics_norm':c.intrinsics_norm.tolist(),
                         'extrinsics_c0':c.extrinsics_c0.tolist()} for c in cameras])


def experiment_protocol(path, scene_dir, inputs):
    if path is None:
        return {'schema_version':2,'scenes':[{
            'id':f'provided/{scene_dir.name}','family':'provided_scene_development',
            'split':'development','used_for_design':True,
            'conditioning':sorted(set(inputs['images'].values())),'heldout':[],
            'prior_views':None,'geometry_protocol':'provided_geometry'}]}
    document = json.loads(Path(path).read_text())
    audit_protocol(document)
    if len(document['scenes']) != 1:
        raise ValueError('one scene per texture producer is required')
    declared = document.get('producer_inputs',{})
    for key in ('mesh','transforms','cameras','images'):
        if not declared.get(key) or declared[key] != inputs.get(key):
            raise ValueError(f'protocol producer input differs: {key}')
    if 'points' in declared and declared['points'] != inputs.get('points'):
        raise ValueError('protocol point prior differs')
    allowed = set(document['scenes'][0]['conditioning'])
    if not set(inputs['images'].values()) <= allowed:
        raise ValueError('texture source is not declared conditioning input')
    return document


def run(args):
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    from nb_code.texture_projection.atlas_baker import rasterize_uv_atlas, export_textured_part_glb
    from nb_code.texture_projection.rasterizer import rasterize_visible_faces, create_rasterizer_context
    import torch
    import trimesh

    if not torch.cuda.is_available():
        raise RuntimeError('This real-mesh experiment requires the existing CUDA/nvdiffrast environment')
    start = time.monotonic()
    scene_dir,output = args.scene_dir.resolve(),args.output.resolve()
    bundle = filter_camera_bundle(load_camera_bundle(scene_dir/'cameras.json',scene_dir/'chunk_transforms.json'),args.cameras)
    cameras = tuple(sorted(bundle.cameras,key=lambda c:c.index))
    detection_document = json.loads(args.detections.read_text())
    if detection_document.get('schema_version')!=2 or detection_document.get('transcripts_stored') is not False:
        raise ValueError('input-only schema2 detections without transcripts are required')
    inputs = {'mesh':hash_file(scene_dir/'scene.glb'),'cameras':calibration_identity(cameras),
              'transforms':hash_file(scene_dir/'chunk_transforms.json'),'detections':hash_file(args.detections),
              'images':{str(c.index):hash_file(c.image_path) for c in cameras}}
    modules = [Path(__file__),*sorted(Path(__file__).parent.joinpath('texture_reliability').glob('*.py'))]
    inputs['code'] = {p.name:hash_file(p) for p in modules}
    points_path = args.points if args.points else scene_dir/'clean_points.ply'
    if points_path.is_file():
        inputs['points'] = hash_file(points_path)
    protocol = experiment_protocol(getattr(args,'protocol',None),scene_dir,inputs)
    inputs['protocol'] = fingerprint(protocol)
    for c in cameras:
        entry = detection_document['cameras'].get(str(c.index))
        if entry is None or entry['image_sha256'] != inputs['images'][str(c.index)]:
            raise ValueError(f'detection image digest mismatch for camera {c.index}')
    config = {'implementation':'s0-s2-v2-complete-surface-membership','part':args.part,'atlas_size':args.atlas_size,
        'visibility_size':args.visibility_size,'cell_size':args.cell_size,'smoothness':args.smoothness,
        'depth_rtol':args.depth_rtol,'points_frame':args.points_frame,'cameras':[c.index for c in cameras],
        'visibility_mode':args.visibility_mode,
        'proposal_policy':args.proposal_policy,
        'export_glb':not args.no_glb,'unary':'development clipped sharpness gain, not a learned correspondence risk'}
    signature = fingerprint({'inputs':inputs,'config':config})
    output.mkdir(parents=True,exist_ok=True)
    if (output/'report.json').exists():
        previous = json.loads((output/'report.json').read_text())
        if previous.get('fingerprint')!=signature:
            raise ValueError('completed inputs/config changed; choose a fresh output directory')
        if any(not (output/name).is_file() or hash_file(output/name)!=digest for name,digest in previous['artifacts'].items()):
            raise ValueError('completed artifact is missing or changed')
        print(f'Reuse verified development result: {output}',flush=True)
        return
    snapshot = output/'code_snapshot'
    snapshot.mkdir(exist_ok=True)
    for module in modules:
        destination = snapshot/module.name
        if destination.exists() and hash_file(destination)!=inputs['code'][module.name]:
            raise ValueError('partial-run code snapshot changed; choose a new output')
        destination.write_bytes(module.read_bytes())
    # No unknown prior provenance is silently upgraded to a held-out claim.
    freeze_protocol(output/'protocol.json',protocol)
    print('load original GLB and full-scene geometry',flush=True)
    scene = load_glb_scene(scene_dir/'scene.glb')
    selected = [p for p in scene.parts if p.name==args.part]
    if len(selected)!=1:
        raise ValueError('selected part must have exactly one instance')
    part = selected[0]
    geometry_digest = _geometry_digest(part)
    vertices = glb_zup_to_original_world(np.array(part.vertices_world,np.float32))
    faces = np.array(part.faces,np.int32)
    points = None
    if points_path.is_file():
        points = np.asarray(trimesh.load(points_path,process=False).vertices,np.float32)
        if args.points_frame=='glb-zup':
            points = glb_zup_to_original_world(points)
    surfaces = build_surfaces(vertices,faces,points=points)
    original = _original_atlas(part,args.atlas_size)
    raster = rasterize_uv_atlas(np.array(part.uv,np.float32),faces,vertices,
                               (args.atlas_size,args.atlas_size),device=args.device)
    coverage = raster.face_ids>=0
    positive = np.zeros_like(coverage)
    positive[coverage] = surfaces.face_area[raster.face_ids[coverage]]>0
    coverage &= positive
    offsets = np.flatnonzero(coverage)
    if not len(offsets):
        raise ValueError('no positive-area UV samples')
    sample_faces = raster.face_ids.ravel()[offsets]
    positions = raster.positions_world.reshape(-1,3)[offsets]
    prior = original.reshape(-1,4)[offsets]
    prior_sharp = np.abs(cv2.Laplacian(original[:,:,:3].astype(np.float32).mean(2)/255.,cv2.CV_32F)).ravel()[offsets]
    del raster
    metadata = {'scope':'development_only','source_hashes':inputs,'config':config}
    cached_paths = [output/'candidates'/f'camera_{c.index:03d}' for c in cameras]
    context = None
    ray_engine = None
    all_vertices,all_faces = None,None
    if any(not path.exists() for path in cached_paths):
        all_vertices = np.empty((scene.vertex_count,3),np.float32)
        all_faces = np.empty((scene.face_count,3),np.int32)
        for geometry in scene.parts:
            all_vertices[geometry.vertex_offset:geometry.vertex_offset+geometry.vertex_count] = glb_zup_to_original_world(np.array(geometry.vertices_world,np.float32))
            all_faces[geometry.face_offset:geometry.face_offset+geometry.face_count] = geometry.faces+geometry.vertex_offset
        if args.visibility_mode=='ray':
            print('build full-scene exact ray acceleration',flush=True)
            ray_engine = ExactVisibility(all_vertices,all_faces)
        else:
            context = create_rasterizer_context(args.device)
    visibility_comparison = []
    if args.reference_candidates:
        reference_report = json.loads((args.reference_candidates/'report.json').read_text())
        with np.load(args.reference_candidates/'regions_and_decisions.npz',allow_pickle=False) as reference_state:
            aligned = np.array_equal(reference_state['sample_offsets'],offsets)
        if reference_report['inputs']['mesh']!=inputs['mesh'] or not aligned:
            raise ValueError('visibility diagnostic reference mesh/sample mapping mismatch')
    proposals = []
    for camera,path in zip(cameras,cached_paths):
        camera_meta = {**metadata,'camera_index':camera.index}
        uv,depth = project_world_points(positions,camera,bundle.world_to_chunk0)
        uv_norm = uv/[camera.width,camera.height]
        if path.exists():
            observation = load_candidate_cache(path,camera_meta)
        else:
            pose = camera.extrinsics_c0@bundle.world_to_chunk0
            # Only one full-scene view is resident at a time. Every scene part
            # participates in occlusion, unlike the old isolated-chunk preview.
            if ray_engine is not None:
                inside = (depth>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<camera.width-1)&(uv[:,1]<camera.height-1)
                origin = np.linalg.solve(pose[:3,:3],-pose[:3,3])
                rays = ray_engine.classify(positions[inside],origin,args.depth_rtol)
                reason = np.full(len(positions),OUTSIDE,np.uint8)
                reason[inside] = rays['reason']
                valid = np.zeros(len(positions),bool)
                valid[inside] = rays['visible']
            else:
                vertices_camera = all_vertices@pose[:3,:3].T+pose[:3,3]
                _,face_image = rasterize_visible_faces(vertices_camera,all_faces,
                    np.diag([args.visibility_size,args.visibility_size,1.])@camera.intrinsics_norm,
                    (args.visibility_size,args.visibility_size),near=.01,far=1000.,
                    context=context,device=args.device,return_face_ids=True)
                points_camera = positions@pose[:3,:3].T+pose[:3,3]
                valid = depth_compatible(points_camera,vertices_camera,all_faces,face_image,
                                         camera.intrinsics_norm,args.depth_rtol)
            with Image.open(camera.image_path) as image:
                rgb = np.asarray(image.convert('RGB'))
            colors = _sample(rgb,uv)
            reduced = cv2.resize(rgb,(args.visibility_size,args.visibility_size),interpolation=cv2.INTER_AREA)
            sharp = np.abs(cv2.Laplacian(reduced.astype(np.float32).mean(2)/255.,cv2.CV_32F))
            sampled_sharp = _sample(sharp,uv_norm*args.visibility_size)
            benefit = np.clip(sampled_sharp-prior_sharp,-.05,.05).astype(np.float32)
            observation = {'valid':valid,'colors':colors,'benefit':benefit}
            if ray_engine is not None:
                observation['visibility_reason'] = reason
            save_candidate_cache(path,camera_meta,observation)
            if ray_engine is None:
                del vertices_camera,face_image,points_camera
            del rgb,reduced
        if args.reference_candidates:
            reference_path = args.reference_candidates/'candidates'/f'camera_{camera.index:03d}'/'arrays.npz'
            with np.load(reference_path,allow_pickle=False) as reference:
                reference_valid = reference['valid']
            visibility_comparison.append({'camera':camera.index,'current_visible':int(observation['valid'].sum()),
                'reference_visible':int(reference_valid.sum()),
                'recovered':int((observation['valid']&~reference_valid).sum()),
                'rejected_reference':int((~observation['valid']&reference_valid).sum()),
                'reasons':{name:int((observation['visibility_reason']==i).sum()) for i,name in enumerate(REASON_NAMES)} if 'visibility_reason' in observation else None})
        entry = detection_document['cameras'][str(camera.index)]['detections']
        detector_labels = detection_label_image(entry,args.visibility_size)
        by_label = proposal_face_ids(detector_labels,uv_norm,sample_faces,observation['valid'])
        face_uv,face_depth = project_world_points(surfaces.centers,camera,bundle.world_to_chunk0)
        by_label = complete_surface_proposals(detector_labels,face_uv/[camera.width,camera.height],
            face_depth,surfaces.face_surface,by_label)
        for label,face_ids in by_label.items():
            detection = entry[label-1]
            kind = detection['kind'] if args.proposal_policy=='typed' else 'input_text_detector'
            proposals.append(DetailProposal(camera.index,f'{camera.index}:{label}',face_ids,float(detection['confidence']),kind))
        print(f'camera {camera.index}: valid={observation["valid"].sum()}/{len(offsets)}, projected proposals={len(by_label)}',flush=True)
    del all_vertices,all_faces,context,ray_engine
    torch.cuda.empty_cache()
    print(f'partition physical atoms from {len(proposals)} input proposals',flush=True)
    atoms = partition_atoms(surfaces,proposals,args.cell_size)
    atom_ids = atoms.face_atom[sample_faces]
    represented = np.unique(atom_ids)
    atom_count = len(atoms.area)
    face_samples = np.bincount(sample_faces,minlength=len(faces))
    sample_weight = surfaces.face_area[sample_faces]/face_samples[sample_faces]
    sample_weight /= sample_weight.sum()
    unary = np.zeros((atom_count,len(cameras)+1))
    feasible = np.zeros(unary.shape,bool)
    feasible[:,0] = True
    observations = {}
    for column,(camera,path) in enumerate(zip(cameras,cached_paths),1):
        observation = load_candidate_cache(path,{**metadata,'camera_index':camera.index})
        local_cost,local_feasible = aggregate_candidates(atom_ids,sample_weight,
            observation['valid'][None],observation['benefit'][None])
        unary[:len(local_cost),column] = local_cost[:,1]
        feasible[:len(local_cost),column] = local_feasible[:,1]
        observations[camera.index] = observation['colors'],observation['valid']
    edge_weights = atoms.boundary_weight.copy()
    if edge_weights.sum()>0:
        edge_weights *= args.smoothness/edge_weights.sum()
    camera_ids = np.array([c.index for c in cameras],np.int32)
    for _ in range(len(cameras)+1):
        solved = solve_joint(unary,atoms.edges,edge_weights,feasible)
        composed = compose_atomic(prior,atom_ids,solved.labels,camera_ids,observations)
        if not composed['rejected']:
            break
        for atom,label in composed['rejected']:
            feasible[atom,label] = False
    else:
        raise RuntimeError('atomic revalidation failed to converge')
    atlas = original.copy()
    atlas.reshape(-1,4)[offsets] = composed['rgba']
    Image.fromarray(original).save(output/'original_working.png')
    Image.fromarray(atlas).save(output/'joint_atlas.png')
    support = np.zeros((args.atlas_size,args.atlas_size),np.uint8)
    support.ravel()[offsets] = composed['support']*255
    Image.fromarray(support).save(output/'replacement_support.png')
    palette = np.random.default_rng(123).integers(30,245,size=(len(cameras)+1,3),dtype=np.uint8)
    palette[0] = 40
    source = np.zeros((args.atlas_size*args.atlas_size,3),np.uint8)
    source[offsets] = palette[composed['labels'][atom_ids]]
    Image.fromarray(source.reshape(args.atlas_size,args.atlas_size,3)).save(output/'source_regions.png')
    np.savez_compressed(output/'regions_and_decisions.npz',face_atom=atoms.face_atom,
        atom_area=atoms.area,is_input_detail=atoms.is_detail,is_text_proposal=atoms.is_text,edges=atoms.edges,
        labels=composed['labels'],camera_ids=camera_ids,sample_offsets=offsets,sample_atoms=atom_ids,
        unary=unary,feasible=feasible,edge_weights=edge_weights)
    if _geometry_digest(part)!=geometry_digest:
        raise RuntimeError('experiment modified input geometry/UV')
    if not args.no_glb:
        export_textured_part_glb(output/f'{args.part}_joint_v2.glb',[part],atlas)
    files = ['protocol.json','original_working.png','joint_atlas.png','replacement_support.png',
             'source_regions.png','regions_and_decisions.npz']
    if not args.no_glb:
        files.append(f'{args.part}_joint_v2.glb')
    detail_area = atoms.area[atoms.is_detail].sum()
    a,b = atoms.edges[:,0],atoms.edges[:,1]
    chosen = composed['labels']
    report = {'fingerprint':signature,'scope':'S0-S2 development only; not a held-out benchmark',
        'config':config,'inputs':inputs,'protocol_audit':audit_protocol(protocol),
        'geometry_uv_unchanged':True,'geometry_uv_sha256':geometry_digest,
        'full_scene_occlusion_faces':scene.face_count,'selected_faces':len(faces),
        'physical_surfaces':int(surfaces.face_surface.max())+1,'point_supported_faces':int(surfaces.point_supported.sum()),
        'input_proposals':len(proposals),'atomic_regions':atom_count,'input_detail_regions':int(atoms.is_detail.sum()),
        'represented_atoms':len(represented),'unrepresented_face_count':int((face_samples==0).sum()),
        'sampled_atlas_coverage':len(offsets)/(args.atlas_size**2),'replacement_pixel_fraction':float(composed['support'].mean()),
        'replacement_sampled_area_fraction':float(sample_weight[composed['support']].sum()),
        'predicted_detail_area_fraction_replaced':float(atoms.area[atoms.is_detail&(chosen>0)].sum()/detail_area) if detail_area else None,
        'support_transition_edges':int(np.count_nonzero((chosen[a]>0)!=(chosen[b]>0))),
        'camera_switch_edges':int(np.count_nonzero((chosen[a]>0)&(chosen[b]>0)&(chosen[a]!=chosen[b]))),
        'atomic_internal_mixed_labels':0,'solver':{'energy':solved.energy,'trace':solved.trace,'converged':solved.converged},
        'elapsed_seconds':time.monotonic()-start,'network_training_allowed':False,
        'visibility_comparison':visibility_comparison,
        'limitations':['Sharpness-gain unary is a development heuristic, not S3 learned risk',
            'Completeness is checked on represented atlas samples, not continuous surface ground truth',
            'Unrepresented and degenerate faces remain unchanged in the original geometry',
            'Input detections are predictions, not evaluation text GT',
            'No held-out RGB evaluation or OCR accuracy claim in this run',
            'Boundary appearance/color seams may remain even with atomic labels'],
        'artifacts':{name:hash_file(output/name) for name in files}}
    _write(output/'report.json',report)
    print(json.dumps({k:report[k] for k in ('scope','atomic_regions','replacement_pixel_fraction','elapsed_seconds')},indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--detections',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--part',default='chunk_007')
    parser.add_argument('--atlas-size',type=int,default=1024)
    parser.add_argument('--visibility-size',type=int,default=1024)
    parser.add_argument('--cell-size',type=float,default=.15,help='Background cell size in original-world mesh units')
    parser.add_argument('--smoothness',type=float,default=.001)
    parser.add_argument('--depth-rtol',type=float,default=1e-5)
    parser.add_argument('--visibility-mode',choices=['raster','ray'],default='raster')
    parser.add_argument('--proposal-policy',choices=['legacy','typed'],default='legacy',help='Typed protects text but subdivides generic edge/background proposals')
    parser.add_argument('--reference-candidates',type=Path,help='Same-sample old experiment, used only for visibility diagnostic counts')
    parser.add_argument('--points',type=Path)
    parser.add_argument('--points-frame',choices=['original-world','glb-zup'],default='original-world')
    parser.add_argument('--protocol',type=Path,help='Explicit single-scene schema2 protocol bound to mesh, calibration and sources')
    parser.add_argument('--cameras',type=int,nargs='+')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--no-glb',action='store_true')
    args = parser.parse_args()
    if args.atlas_size<64 or args.visibility_size<64 or not np.isfinite(args.cell_size) or args.cell_size<=0 or not np.isfinite(args.smoothness) or args.smoothness<0:
        parser.error('sizes must be >=64, cell size positive, smoothness finite and nonnegative')
    cv2.setNumThreads(1)
    run(args)


if __name__ == '__main__':
    main()
