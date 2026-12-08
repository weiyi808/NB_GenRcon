"""Save fixed-camera unlit texture comparisons; metrics are diagnostics, not held-out scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import trimesh
import nvdiffrast.torch as dr

from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_projection.ply_preview import glb_zup_to_original_world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--part", default="chunk_007")
    parser.add_argument("--atlas", action="append", default=[], help="label=PNG")
    parser.add_argument("--cameras", type=int, nargs="+", default=[11, 20, 26, 44])
    parser.add_argument("--report", type=Path, help="choose four cameras with largest selected surface area")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.report:
        report = json.loads(args.report.read_text())
        ranked = sorted(report["region_selection"]["per_camera"],
                        key=lambda entry: (-entry["selected_area"], entry["camera_index"]))
        args.cameras = [entry["camera_index"] for entry in ranked[:4]]
    scene = trimesh.load(args.scene_dir / "scene.glb", force="scene", process=False)
    mesh = scene.geometry[args.part].copy()
    nodes = [node for node in scene.graph.nodes_geometry if scene.graph[node][1] == args.part]
    if len(nodes) != 1:
        raise ValueError("preview requires exactly one instance of the selected geometry")
    mesh.apply_transform(scene.graph[nodes[0]][0])
    del scene
    vertices = torch.tensor(glb_zup_to_original_world(np.asarray(mesh.vertices, dtype=np.float32)), device="cuda")
    faces = torch.tensor(np.asarray(mesh.faces, dtype=np.int32), device="cuda")
    uv = torch.tensor(np.asarray(mesh.visual.uv, dtype=np.float32), device="cuda")
    bundle = load_camera_bundle(args.scene_dir / "cameras.json", args.scene_dir / "chunk_transforms.json")
    atlases = [("original", mesh.visual.material.baseColorTexture)]
    for spec in args.atlas:
        label, path = spec.split("=", 1)
        with Image.open(path) as image:
            atlases.append((label, image.convert("RGB")))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = dr.RasterizeCudaContext()
    summaries = []
    with torch.inference_mode():
        for camera_id in args.cameras:
            camera = next(c for c in bundle.cameras if c.index == camera_id)
            transform = torch.tensor(camera.extrinsics_c0 @ bundle.world_to_chunk0, dtype=torch.float32, device="cuda")
            xyz = vertices @ transform[:3, :3].T + transform[:3, 3]
            x, y, z = xyz.unbind(1)
            k = camera.intrinsics_norm
            near, far = .01, 1000.
            clip = torch.stack((2*k[0,0]*x+(2*k[0,2]-1)*z,
                                -2*k[1,1]*y+(1-2*k[1,2])*z,
                                (far+near)/(far-near)*z-2*far*near/(far-near), z), 1)
            raster, _ = dr.rasterize(context, clip[None].contiguous(), faces,
                                     resolution=[args.size, args.size], grad_db=False)
            texcoord, _ = dr.interpolate(uv[None], raster, faces)
            mask = torch.flip(raster[0,...,3] > 0, [0]).cpu().numpy()
            with Image.open(camera.image_path) as image:
                source = image.convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
            panels = [("source (not held out)", source)]
            for label, image in atlases:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32)[::-1].copy() / 255.
                texture = torch.tensor(pixels, device="cuda")
                rgb = dr.texture(texture[None], texcoord, filter_mode="linear")[0]
                rgb = torch.flip(rgb, [0]).cpu().numpy()
                rgb[~mask] = .2
                result = np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8)
                Image.fromarray(result).save(args.output_dir / f"camera{camera_id:03d}_{label}.png")
                panels.append((label, Image.fromarray(result)))
                ref = np.asarray(source, dtype=np.float32) / 255.
                summaries.append({"camera": camera_id, "atlas": label,
                                  "visible_pixels": int(mask.sum()),
                                  "observed_mae": float(np.abs(rgb[mask]-ref[mask]).mean()) if mask.any() else None})
                del texture
            sheet = Image.new("RGB", (args.size*len(panels), args.size+28), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (label, image) in enumerate(panels):
                draw.text((index*args.size+8, 6), label, fill="black")
                sheet.paste(image, (index*args.size, 28))
            sheet.save(args.output_dir / f"camera{camera_id:03d}_comparison.png")
            if mask.any():
                rows, columns = np.nonzero(mask)
                box = (max(0, int(columns.min())-8), max(0, int(rows.min())-8),
                       min(args.size, int(columns.max())+9), min(args.size, int(rows.max())+9))
                crops = [(label, image.crop(box)) for label, image in panels]
                crop_width, crop_height = crops[0][1].size
                detail = Image.new("RGB", (crop_width*len(crops), crop_height+28), "white")
                draw = ImageDraw.Draw(detail)
                for index, (label, image) in enumerate(crops):
                    draw.text((index*crop_width+4, 6), label, fill="black")
                    detail.paste(image, (index*crop_width, 28))
                detail.save(args.output_dir / f"camera{camera_id:03d}_detail.png")
    (args.output_dir / "render_metrics.json").write_text(json.dumps({
        "limitation": "Unlit isolated chunk, self-occlusion only; cameras were used for baking. MAE is not held-out accuracy.",
        "measurements": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
