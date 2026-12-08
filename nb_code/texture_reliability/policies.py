"""Comparable replacement decisions; no target images are policy features."""
import cv2
import numpy as np


def patch_mean(array, patch=8):
    height, width = array.shape[:2]
    if height % patch or width % patch:
        raise ValueError("image dimensions must be divisible by patch size")
    shape = (height//patch, patch, width//patch, patch) + array.shape[2:]
    return array.reshape(shape).mean(axis=(1, 3))


def observations(fixture, images, poses, sigma, patch=8):
    from .geometry import project
    from .synthetic import visible_points, render
    size = fixture.texture.shape[0]
    points = fixture.points()
    samples, masks, gradients, probabilities, strict = [], [], [], [], []
    for image, pose in zip(images, poses):
        uv, _ = project(points, pose, fixture.intrinsics)
        uv = uv.reshape(size, size, 2).astype(np.float32)
        color = cv2.remap(image.astype(np.float32), uv[...,0], uv[...,1], cv2.INTER_LINEAR)
        gray = image.astype(np.float32).mean(2)
        gx, gy = np.gradient(gray)
        magnitude = np.sqrt(gx*gx+gy*gy)
        grad = cv2.remap(magnitude, uv[...,0], uv[...,1], cv2.INTER_LINEAR)
        valid = visible_points(fixture, points, pose).reshape(size, size)
        _, nominal_ids = render(fixture, pose)
        nominal_wall = (nominal_ids == 0).astype(np.float32)
        probability = np.zeros((size,size), dtype=np.float32)
        for dx, dy in ((0,0), (-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)):
            probability += cv2.remap(nominal_wall, uv[...,0]+dx*sigma, uv[...,1]+dy*sigma,
                                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)/9
        inside = (uv[...,0]>=0) & (uv[...,0]<size-1) & (uv[...,1]>=0) & (uv[...,1]<size-1)
        samples.append(color)
        masks.append(inside & (probability > 0))
        strict.append(valid)
        probabilities.append(probability)
        gradients.append(grad)
    colors = np.stack(samples)
    valid = np.stack(masks)
    grad = np.stack(gradients)
    supported = valid.any(0)
    masked = np.where(valid[...,None], colors, np.nan)
    # No clean pose, true correspondence, text mask or target RGB is used here.
    with np.errstate(invalid="ignore"):
        consensus = np.nanmedian(masked, axis=0)
    consensus = np.where(supported[...,None], consensus, fixture.prior)
    disagreement = np.abs(colors-consensus).mean(3)
    prior_gap = np.abs(consensus-fixture.prior).mean(2)
    features = []
    for index in range(len(colors)):
        values = np.stack([disagreement[index], np.abs(colors[index]-fixture.prior).mean(2),
                           grad[index], grad[index]*sigma, np.full((size,size), sigma/4),
                           probabilities[index], prior_gap, np.ones((size,size))], -1)
        features.append(patch_mean(values, patch))
    return {"colors": colors, "valid": valid, "gradients": grad,
            "features": np.stack(features), "disagreement": disagreement,
            "support": supported, "prior_gap": prior_gap, "strict_valid": np.stack(strict),
            "visibility_proxy": np.stack(probabilities),
            "state": np.where(np.stack(probabilities)>=.95, 2,
                      np.where(np.stack(masks), 1, 0)).astype(np.uint8)}


def ridge_fit(features, target, strength=1e-3):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or not len(x):
        raise ValueError("invalid calibration rows")
    return np.linalg.solve(x.T@x + strength*len(x)*np.eye(x.shape[1]), x.T@y)


def training_rows(fixture, data, patch=8):
    prior_error = np.abs(fixture.prior-fixture.texture).mean(2)
    rows, targets = [], []
    for index, color in enumerate(data["colors"]):
        valid = patch_mean(data["valid"][index].astype(float), patch) >= .95
        difference = patch_mean(np.abs(color-fixture.texture).mean(2)-prior_error, patch)
        rows.append(data["features"][index][valid])
        targets.append(difference[valid])
    return np.concatenate(rows), np.concatenate(targets)


def choose_sources(fixture, data, method, coverage, coefficients=None, threshold=.05, patch=8, smoothness=0.):
    if not 0 <= coverage <= 1:
        raise ValueError("coverage must be in [0,1]")
    valid = np.stack([patch_mean(x.astype(float), patch) >= .95 for x in data["valid"]])
    grad = np.stack([patch_mean(x, patch) for x in data["gradients"]])
    disagreement = np.stack([patch_mean(x, patch) for x in data["disagreement"]])
    if method in ("hard_fixed", "hard_tuned"):
        valid &= np.stack([patch_mean(x.astype(float), patch)>=.95 for x in data["strict_valid"]])
        costs = -grad
        valid &= disagreement <= threshold
    elif method == "uncertainty":
        costs = disagreement + data["features"][...,3]
    elif method in ("risk", "risk_graph"):
        if coefficients is None:
            raise ValueError("risk policy requires training-only calibration")
        costs = data["features"] @ coefficients
    else:
        raise ValueError(method)
    costs = np.where(valid, costs, np.inf)
    labels = np.argmin(costs, axis=0)
    minimum = np.min(costs, axis=0)
    eligible = np.flatnonzero(np.isfinite(minimum))
    # Absolute coverage target uses the whole physical surface, not own support.
    count = min(len(eligible), int(round(coverage*minimum.size)))
    order = eligible[np.argsort(minimum.ravel()[eligible], kind="stable")[:count]]
    active = np.zeros(minimum.shape, dtype=bool)
    active.ravel()[order] = True
    if method == "risk_graph" and smoothness > 0:
        # Hold replacement support fixed, isolating the source-consistency effect.
        parity = np.indices(labels.shape).sum(0) % 2
        for _ in range(4):
            for half in (0, 1):
                previous = labels.copy()
                best = np.full(labels.shape, np.inf)
                for index, cost in enumerate(costs):
                    penalty = np.zeros(labels.shape)
                    penalty[1:] += active[1:] & active[:-1] & (previous[:-1] != index)
                    penalty[:-1] += active[:-1] & active[1:] & (previous[1:] != index)
                    penalty[:,1:] += active[:,1:] & active[:,:-1] & (previous[:,:-1] != index)
                    penalty[:,:-1] += active[:,:-1] & active[:,1:] & (previous[:,1:] != index)
                    energy = cost + smoothness*penalty
                    improve = (energy < best) & (parity == half) & active
                    labels[improve] = index
                    best[improve] = energy[improve]
    pixel_labels = np.repeat(np.repeat(labels, patch, axis=0), patch, axis=1)
    support = np.repeat(np.repeat(active, patch, axis=0), patch, axis=1)
    colors = data["colors"]
    yy, xx = np.indices(support.shape)
    support &= data["valid"][pixel_labels, yy, xx]
    output = fixture.prior.copy()
    output[support] = colors[pixel_labels[support], yy[support], xx[support]]
    return output, support, pixel_labels
