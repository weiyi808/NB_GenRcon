"""Isolate UV/filtering artifacts from source selection; not a held-out benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nb_code.run_joint_texture_v2 import _sample
from nb_code.texture_projection.cameras import load_camera_bundle, project_world_points
from nb_code.texture_reliability.sampling import footprint_contamination


def check_isolation_scope(report,state):
    if report.get('parent'):
        raise ValueError('native parent color transforms are not supported by this UV isolation audit')
    if np.any(state.get('atom_color_offsets',0)) or any(np.any(np.asarray(v)!=0) for v in report.get('surface_color_offsets',{}).values()):
        raise ValueError('nonzero color correction cannot be attributed to UV sampling by this audit')


def run(args):
    with np.load(args.experiment/'regions_and_decisions.npz',allow_pickle=False) as archive:
        check_isolation_scope(json.loads((args.experiment/'report.json').read_text()),archive)
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world
    scene = trimesh.load(args.scene_dir/'scene.glb',force='scene',process=False)
    mesh = scene.geometry[args.part].copy()
    nodes = [n for n in scene.graph.nodes_geometry if scene.graph[n][1]==args.part]
    if len(nodes)!=1:
        raise ValueError('one geometry instance required')
    mesh.apply_transform(scene.graph[nodes[0]][0])
    del scene
    state = np.load(args.experiment/'regions_and_decisions.npz',allow_pickle=False)
    face_labels = state['labels'][state['face_atom']]
    camera_ids = state['camera_ids']
    atlas = np.asarray(Image.open(args.experiment/'joint_atlas.png').convert('RGB')).copy()
    original = np.asarray(Image.open(args.experiment/'original_working.png').convert('RGB')).copy()
    texel_labels = np.zeros(atlas.shape[:2],np.int32)
    texel_labels.ravel()[state['sample_offsets']] = state['labels'][state['sample_atoms']]
    world = glb_zup_to_original_world(np.asarray(mesh.vertices,np.float32))
    vertices = torch.tensor(world,device='cuda')
    faces = torch.tensor(np.asarray(mesh.faces,np.int32),device='cuda')
    uv = torch.tensor(np.asarray(mesh.visual.uv,np.float32),device='cuda')
    normals = np.asarray(mesh.face_normals)
    horizontal = np.abs(normals[:,2])>.85
    bundle = load_camera_bundle(args.scene_dir/'cameras.json',args.scene_dir/'chunk_transforms.json')
    camera_map = {c.index:c for c in bundle.cameras}
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    context = dr.RasterizeCudaContext()
    rows = []
    with torch.inference_mode():
        for index in args.cameras:
            camera = camera_map[index]
            pose = torch.tensor(camera.extrinsics_c0@bundle.world_to_chunk0,dtype=torch.float32,device='cuda')
            xyz = vertices@pose[:3,:3].T+pose[:3,3]
            x,y,z = xyz.unbind(1)
            k = camera.intrinsics_norm
            near,far = .01,1000.
            clip = torch.stack((2*k[0,0]*x+(2*k[0,2]-1)*z,-2*k[1,1]*y+(1-2*k[1,2])*z,
                (far+near)/(far-near)*z-2*far*near/(far-near),z),1)
            raster,_ = dr.rasterize(context,clip[None].contiguous(),faces,resolution=[args.size,args.size],grad_db=False)
            texcoord,_ = dr.interpolate(uv[None],raster,faces)
            positions,_ = dr.interpolate(vertices[None],raster,faces)
            face_image = torch.flip(raster[0,:,:,3].to(torch.int64)-1,[0]).cpu().numpy()
            texcoord_cpu = torch.flip(texcoord[0],[0]).cpu().numpy()
            positions_cpu = torch.flip(positions[0],[0]).cpu().numpy()
            coverage = face_image>=0
            pixels = np.flatnonzero(coverage)
            ids = face_image.ravel()[pixels]
            labels = face_labels[ids]
            rendered = {}
            for name,image in [('prior',original),('atlas',atlas)]:
                texture = torch.tensor(image[::-1].copy()/255.,dtype=torch.float32,device='cuda')
                rgb = dr.texture(texture[None],texcoord,filter_mode='linear')[0]
                rendered[name] = torch.flip(rgb,[0]).cpu().numpy()
            direct = rendered['prior'].copy()
            points = positions_cpu.reshape(-1,3)[pixels]
            for label in np.unique(labels[labels>0]):
                source = camera_map[int(camera_ids[label-1])]
                chosen = labels==label
                projection,depth = project_world_points(points[chosen],source,bundle.world_to_chunk0)
                inside = (depth>0)&np.isfinite(projection).all(1)&(projection[:,0]>=0)&(projection[:,1]>=0)&(projection[:,0]<source.width-1)&(projection[:,1]<source.height-1)
                with Image.open(source.image_path) as image:
                    colors = _sample(np.asarray(image.convert('RGB')),projection)/255.
                selected = pixels[chosen][inside]
                direct.reshape(-1,3)[selected] = colors[inside]
            projected = labels>0
            uv_samples = texcoord_cpu.reshape(-1,2)[pixels]
            footprint = footprint_contamination(texel_labels,uv_samples,labels)
            horizontal_samples = horizontal[ids]
            difference = np.abs(rendered['atlas'].reshape(-1,3)[pixels]-direct.reshape(-1,3)[pixels]).mean(1)
            record = {'camera':index,'visible_pixels':len(pixels),'projected_pixels':int(projected.sum())}
            for name,mask in [('all',np.ones(len(pixels),bool)),('projected',projected),
                              ('projected_horizontal',projected&horizontal_samples),
                              ('projected_vertical',projected&~horizontal_samples)]:
                record[name] = {'samples':int(mask.sum()),
                    'atlas_direct_mae':float(difference[mask].mean()) if mask.any() else None,
                    'foreign_footprint_weight':float(footprint['foreign_weight'][mask].mean()) if mask.any() else None,
                    'mixed_fraction':float(footprint['mixed'][mask].mean()) if mask.any() else None}
            rows.append(record)
            with Image.open(camera.image_path) as image:
                source = image.convert('RGB').resize((args.size,args.size))
            panels = [('source (conditioning)',source)]
            for name,values in [('prior',rendered['prior']),('atlas',rendered['atlas']),('direct same labels',direct)]:
                values = values.copy()
                values[~coverage] = .16
                image = Image.fromarray(np.rint(np.clip(values,0,1)*255).astype('uint8'))
                image.save(output/f'camera{index:03d}_{name.replace(" ","_")}.png')
                panels.append((name,image))
            sheet = Image.new('RGB',(args.size*len(panels),args.size+28),'white')
            draw = ImageDraw.Draw(sheet)
            for col,(name,image) in enumerate(panels):
                draw.text((col*args.size+8,6),name,fill='black')
                sheet.paste(image,(col*args.size,28))
            sheet.save(output/f'camera{index:03d}_isolation.png')
    report = {'scope':'counterfactual same-label rendering audit, not a valid new bake or held-out score',
        'limitations':['Target preview uses isolated-part self-occlusion',
            'Direct sampling bypasses atlas and does not revalidate per-pixel visibility',
            'Foreign provenance is not itself proof of wrong RGB; report direct color error too'],
        'measurements':rows}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--part',default='chunk_007')
    parser.add_argument('--cameras',type=int,nargs='+',default=[11,26,44])
    parser.add_argument('--size',type=int,default=1024)
    run(parser.parse_args())
