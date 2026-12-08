"""Save unlit fixed-view comparisons of disjoint photo-native GLB materials."""
import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--glb',type=Path,required=True)
    parser.add_argument('--part',default='chunk_007')
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cameras',type=int,nargs='+',default=[11,26,44])
    parser.add_argument('--size',type=int,default=1024)
    parser.add_argument('--save-evidence',action='store_true',help='Save actual GLB source pixels/face IDs for independent evaluation')
    args = parser.parse_args()
    import trimesh
    import torch
    import nvdiffrast.torch as dr
    from nb_code.texture_projection.cameras import load_camera_bundle
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    from nb_code.texture_reliability.view_prior import ScreenPrior
    from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint
    from nb_code.texture_reliability.render_evidence import source_provenance
    if args.save_evidence and (args.output/'report.json').exists():
        raise ValueError('evaluation render is immutable; choose a fresh output directory')
    original = load_glb_scene(args.scene_dir/'scene.glb')
    part = next(p for p in original.parts if p.name==args.part)
    export_report,partition = {},{}
    if args.save_evidence:
        export_report = json.loads((args.glb.parent/'report.json').read_text())
        if hash_file(args.glb)!=export_report['glb_sha256']:
            raise ValueError('GLB source digest differs from photo export report')
        with np.load(args.glb.parent/'face_partition.npz',allow_pickle=False) as archive:
            partition = {k:archive[k] for k in archive.files}
    loaded = trimesh.load(args.glb,force='scene',process=False)
    vertices,faces,uv,face_material,images = [],[],[],[],[]
    names,original_faces,original_uv = [],[],[]
    offset = 0
    for material_id,node in enumerate(loaded.graph.nodes_geometry):
        transform,name = loaded.graph[node]
        mesh = loaded.geometry[name]
        names.append(name)
        xyz = trimesh.transform_points(mesh.vertices,transform).astype(np.float32)
        vertices.append(glb_zup_to_original_world(xyz))
        faces.append(np.asarray(mesh.faces,np.int32)+offset)
        uv.append(np.asarray(mesh.visual.uv,np.float32))
        face_material.append(np.full(len(mesh.faces),material_id,np.int32))
        images.append(np.asarray(mesh.visual.material.baseColorTexture.convert('RGB')))
        if args.save_evidence:
            ids = partition[name]
            unique = np.unique(np.asarray(part.faces)[ids])
            if len(ids)!=len(mesh.faces) or len(unique)!=len(mesh.vertices):
                raise ValueError('photo partition does not match GLB topology')
            if not np.allclose(xyz,np.asarray(part.vertices_world)[unique],atol=1e-6,rtol=0):
                raise ValueError('photo partition vertex identity mismatch')
            if not np.array_equal(np.asarray(mesh.faces),np.searchsorted(unique,np.asarray(part.faces)[ids])):
                raise ValueError('photo partition face identity mismatch')
            original_faces.append(ids)
            original_uv.append(np.asarray(part.uv)[unique])
        offset += len(mesh.vertices)
    vertices = torch.tensor(np.concatenate(vertices),device='cuda')
    faces = torch.tensor(np.concatenate(faces),device='cuda')
    uv = torch.tensor(np.concatenate(uv),device='cuda')
    face_material = torch.tensor(np.concatenate(face_material),device='cuda')
    if args.save_evidence:
        face_lookup = np.concatenate(original_faces)
        prior_uv = torch.tensor(np.concatenate(original_uv),dtype=torch.float32,device='cuda')
        if not np.array_equal(np.sort(face_lookup),np.arange(len(part.faces))):
            raise ValueError('evaluation partition must contain each original face exactly once')
    with Image.open(args.comparison) as image:
        previous = np.asarray(image.convert('RGB'))
    previous_renderer = ScreenPrior(glb_zup_to_original_world(np.array(part.vertices_world,np.float32)),
        part.faces,part.uv,previous)
    if args.save_evidence:
        prior_renderer = ScreenPrior(glb_zup_to_original_world(np.array(part.vertices_world,np.float32)),
            part.faces,part.uv,np.asarray(part.base_color.convert('RGB')))
    cameras = {c.index:c for c in load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json').cameras}
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    context = dr.RasterizeCudaContext()
    args.output.mkdir(parents=True,exist_ok=True)
    reports = []
    with torch.inference_mode():
        for camera_id in args.cameras:
            c = cameras[camera_id]
            pose_np = c.extrinsics_c0@bundle.world_to_chunk0
            pose = torch.tensor(pose_np,dtype=torch.float32,device='cuda')
            xyz = vertices@pose[:3,:3].T+pose[:3,3]
            x,y,z = xyz.unbind(1)
            k,near,far = c.intrinsics_norm,.01,1000.
            clip = torch.stack((2*k[0,0]*x+(2*k[0,2]-1)*z,-2*k[1,1]*y+(1-2*k[1,2])*z,
                (far+near)/(far-near)*z-2*near*far/(far-near),z),1)
            raster,_ = dr.rasterize(context,clip[None].contiguous(),faces,resolution=[args.size,args.size],grad_db=False)
            texcoord,_ = dr.interpolate(uv[None],raster,faces)
            ids = raster[0,:,:,3].to(torch.int64)-1
            mask = ids>=0
            material_map = torch.where(mask,face_material[torch.clamp(ids,min=0)],-1)
            rgb = torch.full((args.size,args.size,3),.16,device='cuda')
            for index,image in enumerate(images):
                texture = torch.tensor(image[::-1].copy()/255.,dtype=torch.float32,device='cuda')
                sampled = dr.texture(texture[None],texcoord,filter_mode='linear')[0]
                rgb[material_map==index] = sampled[material_map==index]
            rgb = torch.flip(rgb,[0]).cpu().numpy()
            mask = torch.flip(mask,[0]).cpu().numpy()
            if args.save_evidence:
                material_cpu = torch.flip(material_map,[0]).cpu().numpy()
                uv_cpu = torch.flip(texcoord[0],[0]).cpu().numpy()
                source_camera,source_pixel = source_provenance(material_cpu,uv_cpu,names,export_report['materials'])
                face_cpu = torch.flip(ids,[0]).cpu().numpy()
                original_face_ids = np.full(face_cpu.shape,-1,np.int32)
                original_face_ids[mask] = face_lookup[face_cpu[mask]]
                points,_ = dr.interpolate(vertices[None],raster,faces)
                prior_coordinates,_ = dr.interpolate(prior_uv[None],raster,faces)
                np.savez_compressed(args.output/f'camera{camera_id:03d}_evidence.npz',visible=mask,
                    source_camera=source_camera,source_pixel=source_pixel,original_face_ids=original_face_ids,
                    world_positions=torch.flip(points[0],[0]).cpu().numpy(),
                    original_uv=torch.flip(prior_coordinates[0],[0]).cpu().numpy())
                prior_rgb,_ = prior_renderer.render(pose_np,k,args.size)
                prior_rgb[~mask] = .16
                Image.fromarray(np.rint(np.clip(prior_rgb,0,1)*255).astype('uint8')).save(args.output/f'camera{camera_id:03d}_original_prior.png')
            baseline,_ = previous_renderer.render(pose_np,k,args.size)
            baseline[~mask] = .16
            with Image.open(c.image_path) as image:
                source = image.convert('RGB').resize((args.size,args.size),Image.Resampling.LANCZOS)
            panels = [('conditioning source',source),('previous best',Image.fromarray(np.rint(np.clip(baseline,0,1)*255).astype('uint8'))),
                ('photo native',Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype('uint8')))]
            for label,image in panels:
                image.save(args.output/f'camera{camera_id:03d}_{label.replace(" ","_")}.png')
            if mask.any():
                yy,xx = np.nonzero(mask)
                box = (max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(args.size,int(xx.max())+9),min(args.size,int(yy.max())+9))
            else:
                box = (0,0,args.size,args.size)
            width,height = box[2]-box[0],box[3]-box[1]
            sheet = Image.new('RGB',(width*3,height+28),'white')
            draw = ImageDraw.Draw(sheet)
            for index,(label,image) in enumerate(panels):
                draw.text((index*width+6,6),label,fill='black')
                sheet.paste(image.crop(box),(index*width,28))
            sheet.save(args.output/f'camera{camera_id:03d}_detail.png')
            reports.append({'camera':camera_id,'visible_pixels':int(mask.sum())})
    report = {'scope':'unlit self-occlusion conditioning view comparison, not held-out quality','views':reports}
    if args.save_evidence:
        inputs = {'glb':hash_file(args.glb),'mesh':hash_file(args.scene_dir/'scene.glb'),
            'cameras':hash_file(args.scene_dir/'cameras.json'),'transforms':hash_file(args.scene_dir/'chunk_transforms.json'),
            'export_report':hash_file(args.glb.parent/'report.json'),'partition':hash_file(args.glb.parent/'face_partition.npz'),
            'images':{str(i):hash_file(c.image_path) for i,c in cameras.items()},
            'renderer':hash_file(__file__),'helper':hash_file(Path(__file__).parent/'texture_reliability'/'render_evidence.py')}
        manifest = {'schema_version':1,'part':args.part,'size':args.size,'inputs':inputs,
            'fingerprint':fingerprint({'inputs':inputs,'part':args.part,'size':args.size,'cameras':args.cameras}),
            'scope':report['scope'],'annotations_used_in_render':False,
            'files':{p.name:hash_file(p) for p in args.output.iterdir() if p.suffix in {'.npz','.png'}}}
        (args.output/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        report['evidence_manifest_sha256'] = hash_file(args.output/'evidence_manifest.json')
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
