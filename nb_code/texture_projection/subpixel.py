"""Recover tiny raster-missed faces using the visible surface's local plane."""
import numpy as np


def recover_subpixel_faces(vertices, faces, intrinsics, face_ids, visible_ids, depth_rtol=1e-5):
    """Accept <=3px footprints only when centroid agrees with front-surface depth.

    The comparison intersects the visible pixel's triangle plane at the exact
    centroid ray, avoiding a fixed depth tolerance that leaks through thin walls.
    Silhouette pixels without a foreground sample remain unsupported.
    """
    if not np.isfinite(depth_rtol) or not 1e-6 <= depth_rtol <= 1e-4:
        raise ValueError("subpixel depth tolerance must be in [1e-6, 1e-4]")
    height, width = face_ids.shape
    known = np.zeros(len(faces), dtype=bool)
    known[visible_ids] = True
    recovered = []
    for start in range(0, len(faces), 65536):
        ids = np.arange(start, min(start + 65536, len(faces)))
        ids = ids[~known[ids]]
        tri = vertices[faces[ids]]
        positive = np.all(tri[..., 2] > 0, axis=1)
        ids, tri = ids[positive], tri[positive]
        if not len(ids):
            continue
        projected = tri @ intrinsics.T
        uv = projected[..., :2] / projected[..., 2:3]
        center = tri.mean(axis=1)
        q = center @ intrinsics.T
        xy = q[:, :2] / q[:, 2:3]
        valid = (np.isfinite(xy).all(1) & (xy[:,0] >= 0) & (xy[:,0] < width)
                 & (xy[:,1] >= 0) & (xy[:,1] < height)
                 & (np.ptp(uv, axis=1).max(axis=1) <= 3.))
        ids, center, xy = ids[valid], center[valid], xy[valid]
        pixel = np.floor(xy).astype(np.int64)
        hit = face_ids[pixel[:,1], pixel[:,0]]
        valid = hit >= 0
        ids, center, hit = ids[valid], center[valid], hit[valid]
        foreground = vertices[faces[hit]]
        normal = np.cross(foreground[:,1]-foreground[:,0], foreground[:,2]-foreground[:,0])
        ray = center / center[:,2:3]
        denominator = np.einsum("ij,ij->i", normal, ray)
        numerator = np.einsum("ij,ij->i", normal, foreground[:,0])
        depth = np.divide(numerator, denominator, out=np.full(len(ids), np.nan),
                          where=np.abs(denominator) > 1e-12)
        agrees = (depth > 0) & (np.abs(center[:,2]-depth) <= np.maximum(1e-6, np.abs(depth)*depth_rtol))
        recovered.append(ids[agrees])
    if not recovered:
        return visible_ids.copy()
    return np.union1d(visible_ids, np.concatenate(recovered)).astype(np.int32)
