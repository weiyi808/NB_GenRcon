"""Conservative whole-surface contradictions from observed training landmarks."""
import numpy as np


def compact_surface_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any():
        raise ValueError('Nonnegative integer surface IDs required')
    keys, mapped = np.unique(ids, return_inverse=True)
    return mapped, keys


def aggregate_track_risk(surface_ids, point_ids, camera_ids, ray_parameters, surface_count,
                         depth_rtol=.02, min_points=16, min_cameras=3, contradiction_fraction=.8):
    arrays = [np.asarray(a) for a in (surface_ids, point_ids, camera_ids, ray_parameters)]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError('Matching one-dimensional observation arrays required')
    if (not isinstance(surface_count, (int, np.integer)) or surface_count < 0 or
            not np.isfinite(depth_rtol) or not 0 < depth_rtol < 1 or
            not np.isfinite(contradiction_fraction) or not 0 < contradiction_fraction <= 1 or
            any(not isinstance(n, (int, np.integer)) or n <= 0 for n in (min_points, min_cameras))):
        raise ValueError('Invalid thresholds or surface count')
    surfaces, points, cameras, parameters = arrays
    if any(not np.issubdtype(a.dtype, np.integer) for a in arrays[:3]):
        raise ValueError('Integer observation identities required')
    if ((surfaces < -1).any() or (surfaces >= surface_count).any() or
            (points < 0).any() or (cameras < 0).any()):
        raise ValueError('Observation identity outside valid range')
    hit = (surfaces >= 0) & np.isfinite(parameters) & (parameters > 0)
    early = hit & (parameters < 1 - depth_rtol)
    late = hit & (parameters > 1 + depth_rtol)

    def counts(mask):
        return np.bincount(surfaces[mask], minlength=surface_count)

    def unique_counts(mask, identity):
        pairs = np.unique(np.column_stack((surfaces[mask], identity[mask])), axis=0)
        return np.bincount(pairs[:, 0], minlength=surface_count)

    hits, contradictions = counts(hit), counts(early)
    point_count, camera_count = unique_counts(early, points), unique_counts(early, cameras)
    fraction = np.divide(contradictions, hits, out=np.zeros(surface_count), where=hits > 0)
    blocked = ((point_count >= min_points) & (camera_count >= min_cameras) &
               (fraction >= contradiction_fraction))
    return dict(blocked=blocked, hit_observations=hits, early_observations=contradictions,
                late_observations=counts(late), unique_early_points=point_count,
                unique_early_cameras=camera_count, early_fraction=fraction)


def guard_surface_labels(labels, atom_surface, blocked):
    labels, atom_surface, blocked = map(np.asarray, (labels, atom_surface, blocked))
    if (labels.ndim != 1 or labels.shape != atom_surface.shape or blocked.ndim != 1 or
            not np.issubdtype(labels.dtype, np.integer) or
            not np.issubdtype(atom_surface.dtype, np.integer) or blocked.dtype != np.bool_ or
            (labels < 0).any() or (atom_surface < 0).any() or
            (len(atom_surface) and atom_surface.max() >= len(blocked))):
        raise ValueError('Valid atomic labels, matching surfaces and boolean guard required')
    result = labels.copy()
    result[blocked[atom_surface]] = 0
    return result
