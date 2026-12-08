"""Save full-scene, unlit held-out previews; not a benchmark metric implementation."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nb_code.texture_reliability.view_protocol import evaluation_cameras


def is_native_photo_part(name):
    return re.fullmatch(r'chunk_\d{3}_camera\d{3}(?:_rgb_-?\d+_-?\d+_-?\d+)?', name) is not None


def camera_clip(vertices, pose, intrinsics, width, height, near=.01, far=1000.):
    xyz = np.asarray(vertices) @ np.asarray(pose)[:3, :3].T + np.asarray(pose)[:3, 3]
    x, y, z = xyz.T
    k = np.asarray(intrinsics)
    return np.stack((2*k[0, 0]/width*x+(2*k[0, 2]/width-1)*z,
                     -2*k[1, 1]/height*y+(1-2*k[1, 2]/height)*z,
                     (far+near)/(far-near)*z-2*near*far/(far-near), z), 1).astype(np.float32)


def base_color_pixels(part):
    pixels = np.asarray(part.base_color.convert('RGB'), np.float32)/255.
    factor = part.material.baseColorFactor
    if factor is not None and part.material.baseColorTexture is not None:
        pixels = pixels * (np.asarray(factor, np.float32)[:3]/255.)
    return pixels


def raster_batches(faces, limit=None):
    import torch
    count = len(faces)
    if limit is not None and not 1<=limit<=1_000_000:
        raise ValueError('explicit raster face batch must be between 1 and 1000000')
    limit = limit if limit is not None else (1_000_000 if count>=2**24 else count)
    if limit<=0:
        raise ValueError('raster face batch must be positive')
    if count<=limit:
        return [(0,None,faces)]
    source = faces.cpu().numpy()
    batches = []
    for start in range(0,count,limit):
        vertices,inverse = np.unique(source[start:start+limit].reshape(-1),return_inverse=True)
        batches.append((start,torch.as_tensor(vertices,dtype=torch.int64,device=faces.device),
                        torch.as_tensor(inverse.reshape(-1,3),dtype=torch.int32,device=faces.device)))
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--glb', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', type=int, nargs='+')
    parser.add_argument('--max-side', type=int, default=1024)
    parser.add_argument('--label', default='original GenRecon (smoke)')
    parser.add_argument('--conditioning-views', action='store_true', help='Explicit input-view diagnostics, never held-out evaluation')
    parser.add_argument('--source-scene', type=Path, help='Frozen local source directory for conditioning diagnostics')
    parser.add_argument('--raster-face-batch',type=int,help='Compact face batches with global depth composition; auto for very large meshes')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a fresh preview output directory')
    if args.max_side <= 0:
        raise ValueError('max-side must be positive')
    manifest = json.loads(args.manifest.read_text())
    if args.conditioning_views:
        from nb_code.prepare_local_texture import verify_local_manifest
        verify_local_manifest(manifest, args.source_scene)
    cameras = evaluation_cameras(manifest, conditioning=args.conditioning_views)
    indices = args.indices if args.indices is not None else sorted({0, len(cameras)//2, len(cameras)-1})
    if not cameras or any(i < 0 or i >= len(cameras) for i in indices):
        raise ValueError('Invalid test camera indices')
    if not args.conditioning_views and {cameras[i]['name'] for i in indices} & set(manifest['train']):
        raise ValueError('Test cameras overlap training input')
    import torch
    import nvdiffrast.torch as dr
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import glb_zup_to_original_world

    scene = load_glb_scene(args.glb)
    vertices, faces, uv, material_ids, textures = [], [], [], [], []
    offset = 0
    for index, part in enumerate(scene.parts):
        vertices.append(glb_zup_to_original_world(np.asarray(part.vertices_world, np.float32)))
        faces.append(np.asarray(part.faces, np.int32) + offset)
        uv.append(np.asarray(part.uv, np.float32))
        material_ids.append(np.full(len(part.faces), index, np.int64))
        textures.append(base_color_pixels(part))
        offset += len(part.vertices_world)
    vertices = np.concatenate(vertices)
    faces = torch.as_tensor(np.concatenate(faces), dtype=torch.int32, device='cuda')
    uv = torch.as_tensor(np.concatenate(uv), device='cuda')
    material_ids = torch.as_tensor(np.concatenate(material_ids), device='cuda')
    photo_materials = torch.as_tensor([is_native_photo_part(p.name) for p in scene.parts], device='cuda')
    context = dr.RasterizeCudaContext()
    batches = raster_batches(faces,args.raster_face_batch)
    args.output.mkdir(parents=True)
    records = []
    with torch.inference_mode():
        for index in indices:
            camera = cameras[index]
            width, height = camera['width'], camera['height']
            scale = min(1., args.max_side/max(width, height))
            size = (max(1, round(width*scale)), max(1, round(height*scale)))
            clip = torch.as_tensor(camera_clip(vertices, camera['world_to_camera'],
                                   camera['intrinsics'], width, height), device='cuda')
            if len(batches)==1:
                raster, _ = dr.rasterize(context, clip[None].contiguous(), faces,
                                        resolution=[size[1], size[0]], grad_db=False)
                coords, _ = dr.interpolate(uv[None], raster, faces)
                face = raster[0, :, :, 3].to(torch.int64)-1
                valid = face >= 0
                materials = torch.where(valid, material_ids[face.clamp(min=0)], -1)
            else:
                depth = torch.full((size[1],size[0]),float('inf'),device='cuda')
                face = torch.full(depth.shape,torch.iinfo(torch.int64).max,dtype=torch.int64,device='cuda')
                materials = torch.full(depth.shape,-1,dtype=torch.int64,device='cuda')
                coords = torch.zeros((1,size[1],size[0],2),dtype=uv.dtype,device='cuda')
                for start,vertex_ids,local_faces in batches:
                    local_clip,local_uv = clip[vertex_ids],uv[vertex_ids]
                    raster,_ = dr.rasterize(context,local_clip[None].contiguous(),local_faces,
                                           resolution=[size[1],size[0]],grad_db=False)
                    local_coords,_ = dr.interpolate(local_uv[None],raster,local_faces)
                    local_id = raster[0,:,:,3].to(torch.int64)-1
                    global_id = local_id+start
                    z = raster[0,:,:,2]
                    take = (local_id>=0)&((z<depth)|((z==depth)&(global_id<face)))
                    depth[take],face[take] = z[take],global_id[take]
                    coords[0,take] = local_coords[0,take]
                    materials[take] = material_ids[global_id[take]]
                valid = materials>=0
            photo_support = valid & photo_materials[materials.clamp(min=0)]
            rgb = torch.full((size[1], size[0], 3), .16, device='cuda')
            for material, pixels in enumerate(textures):
                texture = torch.as_tensor(pixels[::-1].copy(), device='cuda')
                sampled = dr.texture(texture[None], coords, filter_mode='linear')[0]
                mask = materials == material
                rgb[mask] = sampled[mask]
                del texture, sampled
            rgb = torch.flip(rgb, [0]).cpu().numpy()
            valid = torch.flip(valid, [0]).cpu().numpy()
            photo_support = torch.flip(photo_support, [0]).cpu().numpy()
            prediction = Image.fromarray(np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8))
            with Image.open(camera['image_path']) as source:
                reference = source.convert('RGB').resize(size, Image.Resampling.LANCZOS)
            name = Path(camera['name']).stem
            reference.save(args.output/f'{name}_reference.png')
            prediction.save(args.output/f'{name}_render.png')
            Image.fromarray(valid.astype(np.uint8)*255).save(args.output/f'{name}_visible.png')
            Image.fromarray(photo_support.astype(np.uint8)*255).save(args.output/f'{name}_photo_support.png')
            sheet = Image.new('RGB', (size[0]*2, size[1]+28), 'white')
            draw = ImageDraw.Draw(sheet)
            draw.text((8, 6), 'conditioning input (not held out)' if args.conditioning_views else 'held-out reference', fill='black')
            draw.text((size[0]+8, 6), args.label, fill='black')
            sheet.paste(reference, (0, 28))
            sheet.paste(prediction, (size[0], 28))
            sheet.save(args.output/f'{name}_comparison.png')
            records.append(dict(name=camera['name'], test_index=index, size=size,
                                visible_pixels=int(valid.sum()),
                                photo_projected_visible_pixels=int(photo_support.sum()),
                                photo_projected_visible_fraction=float(photo_support.sum()/valid.sum()) if valid.any() else None))
            print(records[-1], flush=True)
    report = dict(
        scope=('conditioning-only unlit full-scene diagnostics; not held-out quality' if args.conditioning_views
               else 'held-out unlit full-scene visual inspection; not official benchmark scores'),
        view_role='conditioning' if args.conditioning_views else 'heldout',
        photo_attribution='native exporter material-name convention; not GT surface correspondence',
        raster_batches=len(batches),raster_face_batch=args.raster_face_batch,
        glb_sha256=hashlib.sha256(args.glb.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        coordinate_mapping='GLB (x,z,-y) -> aligned COLMAP world; node transforms applied',
        selected_before_inspection='first, middle, last test camera by default',
        records=records,
        artifact_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(args.output.glob('*.png'))},
    )
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
