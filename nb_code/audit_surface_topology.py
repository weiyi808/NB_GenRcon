"""CPU audit of physical versus UV-split topology; never modifies scene geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from nb_code.texture_projection.regions import build_face_regions


def digest_arrays(mesh):
    digest = hashlib.sha256()
    for array in (mesh.vertices, mesh.faces, mesh.visual.uv):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def audit(scene_path, parts, angle):
    scene = trimesh.load(scene_path, force="scene", process=False)
    results = {}
    for name in parts:
        mesh = scene.geometry[name]
        before = digest_arrays(mesh)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        modes = {}
        for enabled in (False, True):
            regions = build_face_regions(vertices, faces, angle, connect_uv_seams=enabled)
            modes["physical" if enabled else "indexed"] = {
                "region_count": regions.region_count,
                "adjacency_edges": int(regions.face_adjacency.nnz // 2),
                "single_face_regions": int(np.count_nonzero(regions.region_face_count == 1)),
                "boundary_faces": int(np.count_nonzero(regions.boundary_face)),
                "largest_region_area": float(regions.region_area.max()),
            }
        if before != digest_arrays(mesh):
            raise RuntimeError("audit modified geometry or UV")
        results[name] = {
            "vertices": len(vertices), "faces": len(faces),
            "duplicate_position_vertices": int(len(vertices) - len(np.unique(vertices, axis=0))),
            "geometry_uv_sha256": before, "geometry_uv_unchanged": True,
            "topology": modes,
        }
    return {"scene": str(Path(scene_path).resolve()), "normal_angle": angle, "parts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["chunk_007"])
    parser.add_argument("--normal-angle", type=float, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.scene, args.parts, args.normal_angle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
