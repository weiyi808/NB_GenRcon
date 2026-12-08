"""Real-image sparse-track diagnostics, not mesh, occlusion-GT or OCR evaluation."""
import numpy as np


def partition_views(ids):
    ordered = list(ids)
    return ([v for n,v in enumerate(ordered) if n % 4 != 3],
            [v for n,v in enumerate(ordered) if n % 4 == 3])


def compare_candidates(colors, gradients, valid, reference, coverage, sigma):
    """Select without reference RGB; compare only afterwards on held-out colors."""
    if not 0 <= coverage <= 1:
        raise ValueError('coverage must be in [0,1]')
    consensus = np.nanmedian(np.where(valid[...,None], colors, np.nan), axis=0)
    disagreement = np.abs(colors-consensus).mean(2)
    scores = {'sharpest': -gradients, 'consensus': disagreement,
              'uncertainty': disagreement+sigma*gradients}
    result = {}
    eligible = valid.any(0) & np.isfinite(reference).all(1)
    # Shared deterministic support prevents differing point selection from
    # masquerading as better source selection at the same coverage.
    points = np.flatnonzero(eligible)
    count = int(round(len(points)*coverage))
    points = np.random.default_rng(42).permutation(points)[:count]
    for method, cost in scores.items():
        source = np.argmin(np.where(valid, cost, np.inf), axis=0)[points]
        prediction = colors[source, points]
        result[method] = {'accepted_points': count, 'eligible_points': int(eligible.sum()),
            'coverage': count/max(1,int(eligible.sum())),
            'heldout_rgb_mae': float(np.abs(prediction-reference[points]).mean()) if count else None,
            'selected_points': points, 'selected_sources': source}
    return result
