"""Identify which original scene parts actually block rejected atomic samples."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from nb_code.texture_reliability.visibility import ExactVisibility,REASON_NAMES,OCCLUDED
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_projection.cameras import load_camera_bundle,project_world_points


def render_samples(archive,face_atom):
    visible,faces,points = archive['visible'],archive['original_face_ids'],archive['world_positions']
    if visible.dtype!=bool or faces.shape!=visible.shape or points.shape!=visible.shape+(3,):
        raise ValueError('matched saved rendering arrays required')
    if np.any(faces[visible]<0) or np.any(faces[visible]>=len(face_atom)) or not np.isfinite(points[visible]).all():
        raise ValueError('saved render face/position identity is invalid')
    return points[visible],face_atom[faces[visible]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--part',default='chunk_006')
    parser.add_argument('--atoms',type=int,nargs='+',default=[2051,2098,2088,1280,1512])
    parser.add_argument('--cameras',type=int,nargs='+',default=[26,48,51])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--render-evidence',type=Path,help='Reuse saved world positions on CPU instead of allocating a CUDA UV raster')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('occlusion audit is immutable; choose a fresh output')
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    report = json.loads((args.base/'report.json').read_text())
    if hash_file(args.scene_dir/'scene.glb')!=report['inputs']['mesh']:
        raise ValueError('occlusion scene differs from cached evidence')
    scene = load_glb_scene(args.scene_dir/'scene.glb')
    part = next(p for p in scene.parts if p.name==args.part)
    vertices,faces = np.empty((scene.vertex_count,3),np.float32),np.empty((scene.face_count,3),np.int32)
    face_part = np.empty(scene.face_count,np.int16)
    names = []
    for index,p in enumerate(scene.parts):
        names.append(p.name)
        vertices[p.vertex_offset:p.vertex_offset+p.vertex_count] = glb_zup_to_original_world(np.array(p.vertices_world,np.float32))
        faces[p.face_offset:p.face_offset+p.face_count] = p.faces+p.vertex_offset
        face_part[p.face_offset:p.face_offset+p.face_count] = index
    engine = ExactVisibility(vertices,faces)
    with np.load(args.base/'regions_and_decisions.npz',allow_pickle=False) as archive:
        state = {k:archive[k] for k in archive.files}
    if args.render_evidence:
        with np.load(args.render_evidence,allow_pickle=False) as archive:
            positions,sample_atoms = render_samples(archive,state['face_atom'])
    else:
        from nb_code.texture_projection.atlas_baker import rasterize_uv_atlas
        size = report['config']['atlas_size']
        raster = rasterize_uv_atlas(np.array(part.uv,np.float32),np.array(part.faces,np.int32),
            glb_zup_to_original_world(np.array(part.vertices_world,np.float32)),(size,size))
        positions = raster.positions_world.reshape(-1,3)[state['sample_offsets']]
        sample_atoms = state['sample_atoms']
        if not np.array_equal(state['face_atom'][raster.face_ids.ravel()[state['sample_offsets']]],sample_atoms):
            raise ValueError('occlusion sample mapping mismatch')
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    cameras = {c.index:c for c in bundle.cameras}
    results = []
    for camera_id in args.cameras:
        c = cameras[camera_id]
        pose = c.extrinsics_c0@bundle.world_to_chunk0
        origin = np.linalg.solve(pose[:3,:3],-pose[:3,3])
        for atom in args.atoms:
            points = positions[sample_atoms==atom]
            uv,depth = project_world_points(points,c,bundle.world_to_chunk0)
            inside = (depth>0)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<c.width-1)&(uv[:,1]>=0)&(uv[:,1]<c.height-1)
            points = points[inside]
            measured = engine.classify(points,origin,report['config']['depth_rtol'])
            blocked = measured['reason']==OCCLUDED
            hits = measured['first_hit_face'][blocked]
            hit_parts = Counter(names[int(i)] for i in face_part[hits])
            gaps = (1-measured['ray_parameter'][blocked])*np.linalg.norm(points[blocked]-origin,axis=1)
            results.append({'camera':camera_id,'atom':atom,'in_image_samples':len(points),
                'reasons':{name:int((measured['reason']==i).sum()) for i,name in enumerate(REASON_NAMES)},
                'occluder_parts':dict(hit_parts),'same_chunk_occluded_samples':int(hit_parts.get(args.part,0)),
                'other_chunk_occluded_samples':int(sum(n for name,n in hit_parts.items() if name!=args.part)),
                'occluder_distance_world_quantiles':np.quantile(gaps,[.1,.5,.9]).tolist() if len(gaps) else None})
    args.output.mkdir(parents=True)
    (args.output/'report.json').write_text(json.dumps({'scope':'input mesh occluder identity audit, not independent surface GT',
        'sample_scope':'saved reference-view visible samples' if args.render_evidence else 'cached atlas centers',
        'base_sha256':hash_file(args.base/'report.json'),'results':results},indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    main()
