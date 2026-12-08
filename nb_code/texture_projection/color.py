"""Image sampling, sharpness, border, and exposure utilities."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _owned_float_image(image: ArrayLike) -> NDArray[np.float32]:
    try:
        array = np.array(image, dtype=np.float32, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be a numeric array") from exc
    if array.ndim not in (2, 3):
        raise ValueError(
            f"image must be a 2D or channel-last 3D array, got {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("image dimensions must be nonempty")
    if array.ndim == 3 and array.shape[2] == 0:
        raise ValueError("image channel dimension must be nonempty")
    if not np.isfinite(array).all():
        raise ValueError("image must contain only finite values")
    return array


@dataclass(frozen=True, eq=False)
class PreparedImage:
    """Owned immutable float32 pixels suitable for repeated image operations."""

    pixels: NDArray[np.float32]

    def __post_init__(self) -> None:
        pixels = _owned_float_image(self.pixels)
        pixels.setflags(write=False)
        object.__setattr__(self, "pixels", pixels)


def prepare_image(image: ArrayLike | PreparedImage) -> PreparedImage:
    """Validate and own image pixels once for repeated sampling."""
    if isinstance(image, PreparedImage):
        return image
    return PreparedImage(image)


def _float_image(image: ArrayLike | PreparedImage) -> NDArray[np.float32]:
    return prepare_image(image).pixels


def _pixel_coordinates(uv: ArrayLike) -> NDArray[np.float64]:
    try:
        coordinates = np.asarray(uv, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("uv must be a numeric array with shape (N, 2)") from exc
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"uv must have shape (N, 2), got {coordinates.shape}")
    if not np.isfinite(coordinates).all():
        raise ValueError("uv must contain only finite values")
    return coordinates


def bilinear_sample(
    image: ArrayLike | PreparedImage,
    uv: ArrayLike,
) -> NDArray[np.float32]:
    """Sample a grayscale or channel image at clamped pixel coordinates."""
    pixels = _float_image(image)
    coordinates = _pixel_coordinates(uv)
    height, width = pixels.shape[:2]
    x = np.clip(coordinates[:, 0], 0.0, width - 1.0)
    y = np.clip(coordinates[:, 1], 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)
    if pixels.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]

    sampled = (
        (1.0 - wx) * (1.0 - wy) * pixels[y0, x0]
        + wx * (1.0 - wy) * pixels[y0, x1]
        + (1.0 - wx) * wy * pixels[y1, x0]
        + wx * wy * pixels[y1, x1]
    )
    return sampled.astype(np.float32, copy=False)


def laplacian_sharpness_map(
    image: ArrayLike,
    kernel_size: int = 5,
) -> NDArray[np.float32]:
    """Return locally averaged squared grayscale Laplacian response."""
    if (
        isinstance(kernel_size, (bool, np.bool_))
        or not isinstance(kernel_size, (int, np.integer))
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError("kernel_size must be an odd positive integer")
    pixels = _float_image(image)
    if pixels.ndim == 2:
        gray = pixels
    elif pixels.shape[2] == 1:
        gray = pixels[..., 0]
    elif pixels.shape[2] == 3:
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    elif pixels.shape[2] == 4:
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGBA2GRAY)
    else:
        raise ValueError("image must have 1, 3, or 4 channels")

    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    with np.errstate(over="ignore", invalid="ignore"):
        response = laplacian * laplacian
    averaged = cv2.boxFilter(
        response,
        ddepth=cv2.CV_32F,
        ksize=(int(kernel_size), int(kernel_size)),
        normalize=True,
    )
    float_max = np.finfo(np.float32).max
    return np.nan_to_num(
        averaged,
        nan=0.0,
        posinf=float_max,
        neginf=0.0,
    ).clip(0.0, float_max).astype(np.float32, copy=False)


def border_confidence(
    uv: ArrayLike,
    width: int,
    height: int,
    margin_fraction: float,
) -> NDArray[np.float32]:
    """Measure pixel-coordinate confidence from zero at image borders to one."""
    for dimension in (width, height):
        if (
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or dimension <= 0
        ):
            raise ValueError("width and height must be positive integers")
    if isinstance(margin_fraction, (bool, np.bool_)):
        raise ValueError("margin_fraction must be finite and in [0, 0.5]")
    try:
        margin = float(margin_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("margin_fraction must be finite and in [0, 0.5]") from exc
    if not np.isfinite(margin) or not 0.0 <= margin <= 0.5:
        raise ValueError("margin_fraction must be finite and in [0, 0.5]")
    coordinates = _pixel_coordinates(uv)

    x_distance = np.minimum(coordinates[:, 0], width - 1.0 - coordinates[:, 0])
    y_distance = np.minimum(coordinates[:, 1], height - 1.0 - coordinates[:, 1])
    if margin == 0.0:
        confidence = ((x_distance > 0.0) & (y_distance > 0.0)).astype(np.float32)
    else:
        x_margin = margin * (width - 1.0)
        y_margin = margin * (height - 1.0)
        x_confidence = np.zeros_like(x_distance)
        y_confidence = np.zeros_like(y_distance)
        if x_margin > 0.0:
            x_confidence = x_distance / x_margin
        if y_margin > 0.0:
            y_confidence = y_distance / y_margin
        confidence = np.minimum(x_confidence, y_confidence)
    return np.clip(confidence, 0.0, 1.0).astype(np.float32, copy=False)


def _validated_bounds(
    bounds: tuple[float, float],
    name: str,
    *,
    strict: bool = False,
) -> tuple[float, float]:
    try:
        values = np.asarray(bounds, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two finite bounds") from exc
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain two finite bounds")
    lower, upper = float(values[0]), float(values[1])
    if lower > upper or (strict and lower == upper):
        comparison = "less than" if strict else "no greater than"
        raise ValueError(f"{name} lower bound must be {comparison} its upper bound")
    return lower, upper


def apply_affine_exposure(
    image: ArrayLike,
    gains: ArrayLike,
    biases: ArrayLike,
    *,
    gain_bounds: tuple[float, float] = (0.5, 2.0),
    bias_bounds: tuple[float, float] = (-0.25, 0.25),
    output_bounds: tuple[float, float] = (0.0, 1.0),
) -> NDArray[np.float32]:
    """Apply bounded per-channel gain and bias, then clip the output."""
    pixels = _float_image(image)
    channel_count = 1 if pixels.ndim == 2 else pixels.shape[2]
    try:
        gain = np.asarray(gains, dtype=np.float32)
        bias = np.asarray(biases, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("gains and biases must be numeric per-channel arrays") from exc
    expected_shape = (channel_count,)
    if gain.shape != expected_shape or bias.shape != expected_shape:
        raise ValueError(
            f"gains and biases must have one value per image channel ({channel_count})"
        )
    if not np.isfinite(gain).all() or not np.isfinite(bias).all():
        raise ValueError("gains and biases must contain only finite values")

    gain_min, gain_max = _validated_bounds(gain_bounds, "gain_bounds")
    if gain_min <= 0.0:
        raise ValueError("gain_bounds must be positive")
    bias_min, bias_max = _validated_bounds(bias_bounds, "bias_bounds")
    output_min, output_max = _validated_bounds(
        output_bounds, "output_bounds", strict=True
    )
    gain = np.clip(gain, gain_min, gain_max)
    bias = np.clip(bias, bias_min, bias_max)
    if pixels.ndim == 2:
        gain = gain[0]
        bias = bias[0]

    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = pixels * gain + bias
    adjusted = np.nan_to_num(
        adjusted,
        nan=output_min,
        posinf=output_max,
        neginf=output_min,
    )
    return np.clip(adjusted, output_min, output_max).astype(np.float32, copy=False)
