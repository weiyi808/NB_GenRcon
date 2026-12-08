"""Score camera views and select deterministic per-face candidates."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _normalized_weights(values: NDArray[np.floating]) -> NDArray[np.float32]:
    values64 = values.astype(np.float64, copy=False)
    maxima = values64.max(axis=1, keepdims=True)
    scaled = np.divide(
        values64,
        maxima,
        out=np.zeros_like(values64),
        where=maxima > 0.0,
    )
    sums = scaled.sum(axis=1, keepdims=True)
    weights = np.divide(
        scaled,
        sums,
        out=np.zeros_like(scaled),
        where=sums > 0.0,
    )
    return weights.astype(np.float32, copy=False)


def face_scores(
    visible: ArrayLike,
    projected_area: ArrayLike,
    cosine: ArrayLike,
    sharpness: ArrayLike,
    border: ArrayLike,
) -> NDArray[np.float32]:
    """Combine projection quality terms into finite float32 scores."""
    try:
        terms = (
            np.asarray(visible, dtype=np.float32),
            np.asarray(projected_area, dtype=np.float32),
            np.asarray(cosine, dtype=np.float32),
            np.asarray(sharpness, dtype=np.float32),
            np.asarray(border, dtype=np.float32),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("score inputs must be numeric arrays") from exc
    if any(term.ndim != 1 for term in terms):
        raise ValueError("score inputs must all be one-dimensional")
    expected_shape = terms[0].shape
    if any(term.shape != expected_shape for term in terms[1:]):
        raise ValueError("score inputs must all have the same shape")

    visible_term, area_term, cosine_term, sharpness_term, border_term = terms
    with np.errstate(invalid="ignore", over="ignore"):
        score = visible_term * np.sqrt(np.maximum(area_term, 0.0))
        score *= np.maximum(cosine_term, 0.0) ** 2
        score *= np.maximum(sharpness_term, 0.0)
        score *= np.clip(border_term, 0.0, 1.0)
    return np.where(np.isfinite(score), score, 0.0).astype(np.float32, copy=False)


def select_topk(
    scores_by_face: ArrayLike,
    k: int,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Select and normalize positive finite camera scores for each face."""
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")
    try:
        scores = np.asarray(scores_by_face, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "scores_by_face must be a numeric (faces, cameras) array"
        ) from exc
    if scores.ndim != 2:
        raise ValueError(
            f"scores_by_face must have shape (faces, cameras), got {scores.shape}"
        )
    if scores.shape[1] == 0:
        raise ValueError("scores_by_face must contain at least one camera")

    result_k = min(int(k), scores.shape[1])
    valid = np.isfinite(scores) & (scores > 0.0)
    sortable = np.where(valid, scores, -np.inf)
    ids = np.argsort(-sortable, axis=1, kind="stable")[:, :result_k]
    values = np.take_along_axis(scores, ids, axis=1)
    selected_valid = np.take_along_axis(valid, ids, axis=1)
    values = np.where(selected_valid, values, 0.0)

    ids = np.where(selected_valid, ids, -1)
    return ids.astype(np.int32, copy=False), _normalized_weights(values)


class IncrementalTopK:
    """Maintain float32 O(F*k) score state plus processed camera IDs."""

    def __init__(self, face_count: int, k: int) -> None:
        if (
            isinstance(face_count, (bool, np.bool_))
            or not isinstance(face_count, (int, np.integer))
            or face_count < 0
        ):
            raise ValueError("face_count must be a nonnegative integer")
        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k <= 0
        ):
            raise ValueError("k must be a positive integer")
        self._scores = np.zeros((int(face_count), int(k)), dtype=np.float32)
        self._camera_ids = np.full((int(face_count), int(k)), -1, dtype=np.int32)
        self._processed_camera_ids: set[int] = set()

    @property
    def scores(self) -> NDArray[np.float32]:
        """Return a read-only view of the current sorted score state."""
        view = self._scores.view()
        view.setflags(write=False)
        return view

    @property
    def camera_ids(self) -> NDArray[np.int32]:
        """Return a read-only view of the current sorted camera IDs."""
        view = self._camera_ids.view()
        view.setflags(write=False)
        return view

    def update(self, camera_id: int, scores_by_face: ArrayLike) -> None:
        """Insert one camera's positive finite scores into the bounded state."""
        if (
            isinstance(camera_id, (bool, np.bool_))
            or not isinstance(camera_id, (int, np.integer))
            or not 0 <= camera_id <= np.iinfo(np.int32).max
        ):
            raise ValueError(
                "camera_id must be a nonnegative int32-compatible integer"
            )
        camera_id = int(camera_id)
        if camera_id in self._processed_camera_ids:
            raise ValueError(f"camera_id {camera_id} was already processed")
        try:
            incoming_wide = np.asarray(scores_by_face, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "scores_by_face must be a numeric one-dimensional array"
            ) from exc
        expected_shape = (self._scores.shape[0],)
        if incoming_wide.shape != expected_shape:
            raise ValueError(
                "scores_by_face must have shape "
                f"{expected_shape}, got {incoming_wide.shape}"
            )
        finite = np.isfinite(incoming_wide)
        float32_max = np.finfo(np.float32).max
        if np.any(np.abs(incoming_wide[finite]) > float32_max):
            raise ValueError(
                "finite scores must be within the float32 representable range"
            )
        incoming = incoming_wide.astype(np.float32)

        valid = np.isfinite(incoming) & (incoming > 0.0)
        current_valid = self._camera_ids >= 0
        better = current_valid & (
            (self._scores > incoming[:, None])
            | (
                (self._scores == incoming[:, None])
                & (self._camera_ids < camera_id)
            )
        )
        positions = better.sum(axis=1)
        insert = valid & (positions < self._scores.shape[1])
        positions = np.where(insert, positions, self._scores.shape[1])

        columns = np.arange(self._scores.shape[1])[None, :]
        gather_columns = columns - (columns > positions[:, None])
        next_scores = np.take_along_axis(self._scores, gather_columns, axis=1)
        next_ids = np.take_along_axis(self._camera_ids, gather_columns, axis=1)
        insertion_mask = insert[:, None] & (columns == positions[:, None])
        self._scores[...] = np.where(insertion_mask, incoming[:, None], next_scores)
        self._camera_ids[...] = np.where(
            insertion_mask,
            np.int32(camera_id),
            next_ids,
        )
        self._processed_camera_ids.add(camera_id)

    def finalize(self) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
        """Return camera IDs and normalized weights without exposing state."""
        ids = self._camera_ids.copy()
        return ids, _normalized_weights(self._scores)
