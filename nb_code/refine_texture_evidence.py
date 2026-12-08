"""Reuse verified ray candidates with matched-view gain and bounded surface color."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nb_code.run_joint_texture_v2 import _sample, calibration_identity
from nb_code.texture_projection.cameras import load_camera_bundle, filter_camera_bundle, project_world_points
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint
from nb_code.texture_reliability.candidates_v2 import load_candidate_cache, aggregate_candidates, compose_atomic
from nb_code.texture_reliability.projection_v2 import detection_label_image
from nb_code.texture_reliability.surface_v2 import build_surfaces
from nb_code.texture_reliability.evidence import edge_gain, surface_offsets, apply_offsets
from nb_code.texture_reliability.joint_v2 import solve_joint
from nb_code.texture_reliability.anchors import solve_surface_anchors


def selection_support(is_text,is_detail,active_surface,policy,propagate):
    allowed = (is_text if policy=='text' else is_detail if policy=='detail' else np.ones(len(is_text),bool)).copy()
    if propagate:
        allowed |= active_surface
    return allowed


def active_seed_surfaces(is_text,is_detail,atom_surface,gains,feasible,minimum,seed):
    selected = np.asarray(is_text,bool).copy()
    if seed=='detail':
        supported_gain = np.max(np.where(feasible[:,1:].T,gains,-np.inf),axis=0)
        selected |= np.asarray(is_detail,bool)&(supported_gain>minimum)
    elif seed!='text':
        raise ValueError('unknown surface seed policy')
    return np.isin(atom_surface,np.unique(atom_surface[selected]))


def refine(args):
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    from nb_code.texture_projection.atlas_baker import rasterize_uv_atlas, export_textured_part_glb
    from nb_code.texture_reliability.view_prior import ScreenPrior
    base = json.loads((args.base/'report.json').read_text())
    if base['fingerprint']!=fingerprint({'inputs':base['inputs'],'config':base['config']}):
        raise ValueError('base report fingerprint mismatch')
    if base['config'].get('visibility_mode')!='ray':
        raise ValueError('exact-ray evidence is required for this stage')
    scene_dir = args.scene_dir.resolve()
    bundle = filter_camera_bundle(load_camera_bundle(scene_dir/'cameras.json',scene_dir/'chunk_transforms.json'),base['config']['cameras'])
    cameras = tuple(sorted(bundle.cameras,key=lambda c:c.index))
    if calibration_identity(cameras)!=base['inputs']['cameras'] or hash_file(scene_dir/'scene.glb')!=base['inputs']['mesh']:
        raise ValueError('base camera/mesh identity mismatch')
    if hash_file(scene_dir/'chunk_transforms.json')!=base['inputs']['transforms']:
        raise ValueError('base world/chunk transform changed')
    detections = json.loads(args.detections.read_text())
    if hash_file(args.detections)!=base['inputs']['detections']:
        raise ValueError('base input detections mismatch')
    for camera in cameras:
        if hash_file(camera.image_path)!=base['inputs']['images'][str(camera.index)]:
            raise ValueError('base input photo changed')
    config = {'version':'matched-view-detail-v1','policy':args.policy,'offset_limit':args.offset_limit,
        'smoothness':args.smoothness,'min_pattern_gain':args.min_pattern_gain,
        'source_policy':args.source_policy,'surface_background':args.surface_background,'surface_seed':args.surface_seed}
    signature = fingerprint({'base_report':hash_file(args.base/'report.json'),'config':config,
        'code':{p.name:hash_file(p) for p in [Path(__file__),*sorted(Path(__file__).parent.joinpath('texture_reliability').glob('*.py'))]}})
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():
        old = json.loads((args.output/'report.json').read_text())
        if old.get('fingerprint')!=signature:
            raise ValueError('refinement changed; use a new output directory')
        if any(hash_file(args.output/p)!=h for p,h in old['artifacts'].items()):
            raise ValueError('refined artifacts changed')
        print(f'Reuse verified refinement: {args.output}')
        return
    scene = load_glb_scene(scene_dir/'scene.glb')
    part = next(p for p in scene.parts if p.name==base['config']['part'])
    vertices = glb_zup_to_original_world(np.array(part.vertices_world,np.float32))
    faces = np.array(part.faces,np.int32)
    with np.load(args.base/'regions_and_decisions.npz',allow_pickle=False) as source_state:
        state = {k:source_state[k] for k in source_state.files}
    size = base['config']['atlas_size']
    raster = rasterize_uv_atlas(np.array(part.uv,np.float32),faces,vertices,(size,size))
    offsets = state['sample_offsets']
    sample_faces = raster.face_ids.ravel()[offsets]
    if (sample_faces<0).any() or not np.array_equal(state['face_atom'][sample_faces],state['sample_atoms']):
        raise ValueError('base UV sample geometry mismatch')
    positions = raster.positions_world.reshape(-1,3)[offsets]
    prior = np.asarray(Image.open(args.base/'original_working.png').convert('RGBA')).reshape(-1,4)[offsets].copy()
    ids = state['sample_atoms']
    regions = len(state['atom_area'])
    points_path = scene_dir/'clean_points.ply'
    points = None
    if points_path.exists():
        import trimesh
        points = np.asarray(trimesh.load(points_path,process=False).vertices,np.float32)
        if hash_file(points_path)!=base['inputs'].get('points'):
            raise ValueError('base point hints changed')
        if base['config']['points_frame']=='glb-zup':
            points = glb_zup_to_original_world(points)
    surface = build_surfaces(vertices,faces,points)
    group_ids = surface.face_surface[sample_faces]
    counts = np.bincount(sample_faces,minlength=len(faces))
    weights = surface.face_area[sample_faces]/counts[sample_faces]
    weights /= weights.sum()
    mass = np.bincount(ids,weights=weights,minlength=regions)
    normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
    length = np.linalg.norm(normals,axis=1)
    normals = np.divide(normals,length[:,None],out=np.zeros_like(normals),where=length[:,None]>0)
    prior_renderer = ScreenPrior(vertices,faces,part.uv,np.asarray(part.base_color.convert('RGB')))
    observations,offset_records = {},{}
    gains = np.zeros((len(cameras),regions))
    quality = np.zeros_like(gains)
    text_evidence = np.zeros_like(gains)
    feasible = np.zeros((regions,len(cameras)+1),bool)
    feasible[:,0] = True
    metadata = {'scope':'development_only','source_hashes':base['inputs'],'config':base['config']}
    for col,camera in enumerate(cameras):
        evidence = load_candidate_cache(args.base/'candidates'/f'camera_{camera.index:03d}',{**metadata,'camera_index':camera.index})
        valid,colors = evidence['valid'],evidence['colors']
        uv,depth = project_world_points(positions,camera,bundle.world_to_chunk0)
        uv_norm = uv/[camera.width,camera.height]
        definitions = detections['cameras'][str(camera.index)]['detections']
        label_image = detection_label_image(definitions,base['config']['visibility_size'])
        # Do not interpolate categorical IDs: sample nearest for detector ownership.
        labels = np.zeros(len(uv),np.int32)
        inside = np.isfinite(uv_norm).all(1)&(uv_norm[:,0]>=0)&(uv_norm[:,1]>=0)&(uv_norm[:,0]<1)&(uv_norm[:,1]<1)
        pixels = (uv_norm[inside]*base['config']['visibility_size']).astype(np.int32)
        labels[inside] = label_image[pixels[:,1],pixels[:,0]]
        confidence = np.zeros(len(definitions)+1)
        for j,d in enumerate(definitions,1):
            if d['kind']=='input_text_detector':
                confidence[j] = d['confidence']
        vote = confidence[labels]*valid
        text_evidence[col] = np.divide(np.bincount(ids,weights=vote*weights,minlength=regions),mass,
            out=np.zeros(regions),where=mass>0)
        background = valid&~state['is_input_detail'][ids]
        shifts = surface_offsets(colors,prior[:,:3],group_ids,background,args.offset_limit)
        corrected = apply_offsets(colors,group_ids,shifts)
        observations[camera.index] = corrected,valid
        offset_records[str(camera.index)] = shifts.tolist()
        pose = camera.extrinsics_c0@bundle.world_to_chunk0
        rendered,foreground = prior_renderer.render(pose,camera.intrinsics_norm,base['config']['visibility_size'])
        with Image.open(camera.image_path) as image:
            photo = np.asarray(image.convert('RGB').resize((rendered.shape[1],rendered.shape[0]),Image.Resampling.LANCZOS),np.float32)/255.
        gain_image = edge_gain(photo,rendered)
        interior = cv2.erode(foreground.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        gain_image[~interior] = 0
        gain = _sample(gain_image,uv_norm*base['config']['visibility_size'])
        gains[col] = np.divide(np.bincount(ids,weights=gain*weights,minlength=regions),mass,out=np.zeros(regions),where=mass>0)
        origin = np.linalg.solve(pose[:3,:3],-pose[:3,3])
        view = origin-positions
        distance = np.linalg.norm(view,axis=1)
        incidence = np.abs(np.einsum('ij,ij->i',normals[sample_faces],view))/np.maximum(distance,1e-9)
        focal = np.sqrt(camera.intrinsics_norm[0,0]*camera.width*camera.intrinsics_norm[1,1]*camera.height)
        q = incidence*focal/np.maximum(distance,1e-9)
        quality[col] = np.divide(np.bincount(ids,weights=q*weights,minlength=regions),mass,out=np.zeros(regions),where=mass>0)
        _,local_feasible = aggregate_candidates(ids,weights,valid[None],np.zeros((1,len(ids))))
        feasible[:len(local_feasible),col+1] = local_feasible[:,1]
        print(f'evidence camera {camera.index}: full atoms={feasible[:,col+1].sum()}',flush=True)
    best_q = np.max(np.where(feasible[:,1:].T,quality,0),axis=0)
    quality = np.divide(quality,best_q[None],out=np.zeros_like(quality),where=best_q[None]>0)
    quality = np.clip(quality,0,1)
    global_text = text_evidence.max(0)
    is_text = state['is_input_detail']&(global_text>.05)
    first_face = np.full(regions,len(faces),np.int64)
    np.minimum.at(first_face,state['face_atom'],np.arange(len(faces)))
    atom_surface = surface.face_surface[first_face]
    if not np.array_equal(atom_surface[state['face_atom']],surface.face_surface):
        raise ValueError('atomic region crossed physical surfaces')
    active_surface = active_seed_surfaces(is_text,state['is_input_detail'],atom_surface,gains,feasible,
        args.min_pattern_gain,args.surface_seed)
    unary = np.zeros(feasible.shape)
    for col in range(len(cameras)):
        text_gain = .015*global_text+.01*text_evidence[col]+.25*np.clip(gains[col],-.02,.02)
        pattern_gain = np.maximum(gains[col]-args.min_pattern_gain,0.)
        gain = np.where(is_text,text_gain,pattern_gain)
        allowed = selection_support(is_text,state['is_input_detail'],active_surface,args.policy,args.surface_background)
        if args.surface_background:
            gain = np.where(active_surface&~is_text,np.maximum(gain,.004),gain)
        gain = np.where(allowed,gain,0.)
        unary[:,col+1] = mass*(-gain+.002*(1-quality[col]))
        feasible[~allowed,col+1] = False
    edge_weights = state['edge_weights'].copy()
    if edge_weights.sum()>0:
        edge_weights *= args.smoothness/edge_weights.sum()
    solved = (solve_surface_anchors(unary,state['edges'],edge_weights,feasible,atom_surface)
        if args.source_policy=='surface' else solve_joint(unary,state['edges'],edge_weights,feasible))
    composed = compose_atomic(prior,ids,solved.labels,state['camera_ids'],observations)
    if composed['rejected']:
        raise RuntimeError('validated cache/compositor contract failed')
    atlas = np.asarray(Image.open(args.base/'original_working.png').convert('RGBA')).copy()
    atlas.reshape(-1,4)[offsets] = composed['rgba']
    Image.fromarray(atlas).save(args.output/'joint_atlas.png')
    support = np.zeros((size,size),np.uint8)
    support.ravel()[offsets] = composed['support']*255
    Image.fromarray(support).save(args.output/'replacement_support.png')
    np.savez_compressed(args.output/'regions_and_decisions.npz',**{**state,'labels':solved.labels,'unary':unary,
        'feasible':feasible,'edge_weights':edge_weights,'is_predicted_text':is_text,'screen_gains':gains,'view_quality':quality,
        'active_surface':active_surface})
    # Store surface identity so high-resolution source revalidation preserves
    # the same shared-source constraint rather than silently reverting to ICM.
    with np.load(args.output/'regions_and_decisions.npz',allow_pickle=False) as saved:
        complete_state = {k:saved[k] for k in saved.files}
    np.savez_compressed(args.output/'regions_and_decisions.npz',**complete_state,atom_surface=atom_surface)
    Image.open(args.base/'original_working.png').save(args.output/'original_working.png')
    export_textured_part_glb(args.output/f'{part.name}_refined.glb',[part],atlas)
    selected = solved.labels>0
    text_mass = mass[is_text].sum()
    artifact_names = ['joint_atlas.png','original_working.png','replacement_support.png','regions_and_decisions.npz',f'{part.name}_refined.glb']
    report = {'fingerprint':signature,'scope':'development matched-view evidence; not held-out or learned risk',
        'base':str(args.base),'config':config,'replacement_sampled_area':float(weights[composed['support']].sum()),
        'predicted_text_regions':int(is_text.sum()),'complete_predicted_text_regions':int((is_text&selected).sum()),
        'predicted_text_area_replaced':float(mass[is_text&selected].sum()/text_mass) if text_mass else None,
        'non_detail_area_replaced':float(mass[~state['is_input_detail']&selected].sum()),
        'solver':{'energy':solved.energy,'trace':solved.trace,'converged':solved.converged},
        'surface_color_offsets':offset_records,'network_training_allowed':False,
        'limitations':['Text presence is input detection, not GT; region counts are not word accuracy',
            'Text-only policy is targeted enhancement, not full surface recovery',
            'Exact-center geometry visibility does not model image-pose error or source pixel footprint',
            'UV sampling footprint remains a separate validation target'],
        'artifacts':{name:hash_file(args.output/name) for name in artifact_names}}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['replacement_sampled_area','predicted_text_regions','complete_predicted_text_regions','predicted_text_area_replaced']},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--detections',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy',choices=['text','detail','all'],default='detail')
    parser.add_argument('--offset-limit',type=float,default=20.)
    parser.add_argument('--smoothness',type=float,default=.001)
    parser.add_argument('--min-pattern-gain',type=float,default=.002)
    parser.add_argument('--source-policy',choices=['independent','surface'],default='independent')
    parser.add_argument('--surface-background',action='store_true')
    parser.add_argument('--surface-seed',choices=['text','detail'],default='text')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    refine(args)
