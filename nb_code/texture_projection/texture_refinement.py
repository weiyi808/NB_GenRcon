"""Observation-guided high-frequency refinement for generated UV atlases."""

from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    label,
)

from .atlas_baker import BakedAtlas


@dataclass(frozen=True, eq=False)
class TextureRefinement:
    atlas_rgba: NDArray[np.uint8]
    alpha: NDArray[np.float32]
    high_frequency_rgb: NDArray[np.float32]
    direct_texel_count: int
    changed_texel_count: int
    clipped_channel_count: int
    mean_absolute_residual: float
    p95_absolute_residual: float
    max_absolute_residual: float

    def __post_init__(self) -> None:
        expected = (
            ("atlas_rgba", np.dtype(np.uint8), 3),
            ("alpha", np.dtype(np.float32), 2),
            ("high_frequency_rgb", np.dtype(np.float32), 3),
        )
        for name, dtype, dimensions in expected:
            array = getattr(self, name)
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != dtype
                or array.ndim != dimensions
                or not array.flags.owndata
                or array.flags.writeable
            ):
                raise ValueError(
                    f"{name} must be an owned read-only {dtype} array"
                )


def _finite_number(value: object, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


class _SupportComponent(NamedTuple):
    slices: tuple[slice, slice]
    mask: NDArray[np.bool_]


def _freeze_owned(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if array.dtype != dtype or not array.flags.owndata:
        raise RuntimeError("internal refinement output does not own its storage")
    array.setflags(write=False)
    return array


def _validate_inputs(
    original_rgba: object,
    baked: object,
    lowpass_sigma: object,
    strength: object,
) -> tuple[NDArray[np.uint8], BakedAtlas, float, float]:
    if (
        not isinstance(original_rgba, np.ndarray)
        or original_rgba.dtype != np.uint8
        or original_rgba.ndim != 3
        or original_rgba.shape[2] != 4
    ):
        raise ValueError("original_rgba must be uint8 with shape (H, W, 4)")
    if not isinstance(baked, BakedAtlas):
        raise ValueError("baked must be a BakedAtlas")
    if original_rgba.shape != baked.atlas_rgba.shape:
        raise ValueError("original_rgba shape must match the baked atlas shape")
    sigma = _finite_number(lowpass_sigma, "lowpass_sigma")
    if sigma <= 0.0:
        raise ValueError("lowpass_sigma must be positive")
    resolved_strength = _finite_number(strength, "strength")
    if not 0.0 <= resolved_strength <= 2.0:
        raise ValueError("strength must be in [0, 2]")
    return original_rgba, baked, sigma, resolved_strength


def _support_components(baked: BakedAtlas) -> list[_SupportComponent]:
    components: list[_SupportComponent] = []
    connectivity = np.ones((3, 3), dtype=np.uint8)
    for camera_id in np.unique(baked.source_camera[baked.projected_mask]):
        rows, columns = np.nonzero(baked.source_camera == camera_id)
        row_start = int(rows.min())
        row_stop = int(rows.max()) + 1
        column_start = int(columns.min())
        column_stop = int(columns.max()) + 1
        camera_mask = (
            baked.source_camera[
                row_start:row_stop, column_start:column_stop
            ]
            == camera_id
        )
        labels, component_count = label(camera_mask, structure=connectivity)
        for component_id, local_slices in enumerate(
            find_objects(labels), start=1
        ):
            if local_slices is None:
                continue
            local_mask = labels[local_slices] == component_id
            row_slice, column_slice = local_slices
            global_slices = (
                slice(
                    row_start + int(row_slice.start),
                    row_start + int(row_slice.stop),
                ),
                slice(
                    column_start + int(column_slice.start),
                    column_start + int(column_slice.stop),
                ),
            )
            components.append(
                _SupportComponent(
                    global_slices,
                    np.array(local_mask, dtype=bool, copy=True, order="C"),
                )
            )
        if component_count == 0:
            raise RuntimeError("projected camera support has no components")
    return components


def _confidence_alpha(
    baked: BakedAtlas,
    sigma: float,
    components: list[_SupportComponent],
) -> np.ndarray:
    support = baked.projected_mask
    alpha = np.zeros(support.shape, dtype=np.float32)
    camera_ids = np.unique(baked.source_camera[support])
    for camera_id in camera_ids:
        selected = support & (baked.source_camera == camera_id)
        values = baked.confidence[selected]
        lower, upper = np.percentile(values, (10.0, 90.0))
        if upper <= lower:
            alpha[selected] = 1.0
        else:
            normalized = (values - np.float32(lower)) / np.float32(
                upper - lower
            )
            alpha[selected] = np.clip(normalized, 0.0, 1.0)

    feather_scale = np.float32(max(1.0, sigma))
    for component in components:
        padded = np.pad(
            component.mask, 1, mode="constant", constant_values=False
        )
        distance = distance_transform_edt(padded)[1:-1, 1:-1].astype(
            np.float32, copy=False
        )
        distance /= feather_scale
        np.clip(distance, 0.0, 1.0, out=distance)
        alpha_view = alpha[component.slices]
        alpha_view[component.mask] *= distance[component.mask]
    alpha[~support] = 0.0
    return alpha


def _component_high_frequency(
    residual: NDArray[np.float32],
    components: list[_SupportComponent],
    sigma: float,
) -> NDArray[np.float32]:
    high = np.zeros(residual.shape, dtype=np.float32)
    for component in components:
        residual_view = residual[component.slices]
        values = residual_view[component.mask]
        if not values.size or float(values.max() - values.min()) <= 1e-7:
            continue
        weight = component.mask.astype(np.float32)
        denominator = gaussian_filter(
            weight, sigma=sigma, mode="constant", cval=0.0
        )
        numerator = gaussian_filter(
            residual_view * weight,
            sigma=sigma,
            mode="constant",
            cval=0.0,
        )
        np.divide(
            numerator,
            denominator,
            out=numerator,
            where=denominator > np.float32(1e-6),
        )
        high_view = high[component.slices]
        high_view[component.mask] = (
            residual_view[component.mask] - numerator[component.mask]
        )
    return high


def refine_observation_high_frequency(
    original_rgba: NDArray[np.uint8],
    baked: BakedAtlas,
    *,
    lowpass_sigma: float,
    strength: float,
) -> TextureRefinement:
    """Preserve generated color and add confidence-weighted observed detail."""
    original, baked_atlas, sigma, resolved_strength = _validate_inputs(
        original_rgba, baked, lowpass_sigma, strength
    )
    support = baked_atlas.projected_mask
    direct_texel_count = int(np.count_nonzero(support))
    if direct_texel_count == 0:
        raise ValueError("baked atlas must contain directly projected texels")

    components = _support_components(baked_atlas)
    high_frequency = np.empty(
        original.shape[:2] + (3,), dtype=np.float32
    )
    for channel in range(3):
        residual = baked_atlas.atlas_rgba[..., channel].astype(np.float32)
        residual -= original[..., channel]
        residual /= np.float32(255.0)
        residual[~support] = 0.0
        high_frequency[..., channel] = _component_high_frequency(
            residual, components, sigma
        )

    alpha = _confidence_alpha(baked_atlas, sigma, components)
    del components
    output = np.array(original, dtype=np.uint8, copy=True, order="C")
    clipped_channel_count = 0
    effective_alpha = alpha * np.float32(resolved_strength)
    for channel in range(3):
        candidate = original[..., channel].astype(np.float32)
        candidate /= np.float32(255.0)
        candidate += effective_alpha * high_frequency[..., channel]
        clipped_channel_count += int(
            np.count_nonzero((candidate < 0.0) | (candidate > 1.0))
        )
        np.clip(candidate, 0.0, 1.0, out=candidate)
        output[..., channel] = np.rint(candidate * 255.0).astype(np.uint8)
    output[~support] = original[~support]
    output[..., 3] = original[..., 3]

    changed = np.any(output[..., :3] != original[..., :3], axis=2)
    weighted_absolute = np.abs(
        high_frequency[support] * effective_alpha[support, None]
    )
    del effective_alpha
    if weighted_absolute.size:
        mean_absolute = float(np.mean(weighted_absolute))
        p95_absolute = float(np.percentile(weighted_absolute, 95.0))
        max_absolute = float(np.max(weighted_absolute))
    else:
        mean_absolute = p95_absolute = max_absolute = 0.0

    return TextureRefinement(
        atlas_rgba=_freeze_owned(output, np.dtype(np.uint8)),
        alpha=_freeze_owned(alpha, np.dtype(np.float32)),
        high_frequency_rgb=_freeze_owned(
            high_frequency, np.dtype(np.float32)
        ),
        direct_texel_count=direct_texel_count,
        changed_texel_count=int(np.count_nonzero(changed)),
        clipped_channel_count=clipped_channel_count,
        mean_absolute_residual=mean_absolute,
        p95_absolute_residual=p95_absolute,
        max_absolute_residual=max_absolute,
    )
