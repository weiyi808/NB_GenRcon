"""Metric pinhole cameras and bounded SE(3) perturbations for causal tests."""
import cv2
import numpy as np


def look_at(center, target=(0., 0., 0.)):
    center = np.asarray(center, dtype=np.float64)
    forward = np.asarray(target) - center
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, forward])
    pose[:3, 3] = -pose[:3, :3] @ center
    return pose


def validate_pose(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("pose must be finite 4x4")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1.):
        raise ValueError("pose must be SE(3); compose normalization transforms first")
    if not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("invalid homogeneous row")
    return pose


def project(points, pose, intrinsics):
    camera = np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]
    projected = camera @ intrinsics.T
    uv = projected[..., :2] / np.where(np.abs(projected[..., 2:3]) > 1e-12, projected[..., 2:3], np.nan)
    return uv, camera[..., 2]


def normalize_text_pose(pose):
    """Remove only tiny text-serialization rotation roundoff, never scene scale."""
    result = np.asarray(pose, dtype=np.float64).copy()
    rotation = result[:3,:3]
    u, singular, vt = np.linalg.svd(rotation)
    if not np.allclose(singular, 1., atol=1e-4, rtol=0) or np.linalg.det(rotation) <= 0:
        raise ValueError('Not rotation roundoff: compose scene normalization first')
    result[:3,:3] = u @ vt
    validate_pose(result)
    return result


def perturb(pose, points, intrinsics, pixels, seed, kind="mixed"):
    """Choose a fixed SE(3) direction and scale to measured reprojection RMS.

    'bias' callers reuse the same seed for all cameras. It is not presented as
    a sample from a calibrated pose posterior.
    """
    validate_pose(pose)
    if pixels < 0 or not np.isfinite(pixels):
        raise ValueError("pixel RMS must be finite and nonnegative")
    if pixels == 0:
        return pose.copy()
    rng = np.random.default_rng(seed)
    rotation, translation = rng.normal(size=(2, 3))
    if kind == "rotation":
        translation[:] = 0
    elif kind == "translation":
        rotation[:] = 0
    rotation *= .01
    translation *= .02
    clean, _ = project(points, pose, intrinsics)

    def candidate(scale):
        delta = np.eye(4)
        delta[:3, :3] = cv2.Rodrigues(rotation * scale)[0]
        delta[:3, 3] = translation * scale
        result = delta @ pose
        uv, _ = project(points, result, intrinsics)
        rms = np.sqrt(np.mean(np.sum((uv-clean)**2, axis=1)))
        return result, rms

    upper = 1.
    while candidate(upper)[1] < pixels:
        upper *= 2
        if upper > 128:
            raise ValueError("cannot attain requested RMS in local perturbation range")
    lower = 0.
    for _ in range(30):
        middle = (lower + upper) / 2
        if candidate(middle)[1] < pixels:
            lower = middle
        else:
            upper = middle
    return candidate((lower+upper)/2)[0]
