"""Pure selection rules for one-dimensional boundary checks."""

from __future__ import annotations

import math


def _validated(values, scores):
    values = list(values)
    scores = [float(score) for score in scores]
    if not values or len(values) != len(scores):
        raise ValueError("values and scores must have the same non-zero length")
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("scores must be finite")
    return values, scores


def select_first_max(values, scores):
    """Return the value at the first occurrence of the maximum score."""
    values, scores = _validated(values, scores)
    return values[scores.index(max(scores))]


def select_ordered_knee(values, scores):
    """Return the normalized knee before a plateau or later decline.

    Only the non-decreasing search prefix through the first global maximum is
    considered.  Within that prefix, the knee maximizes the vertical distance
    above the straight line joining the normalized endpoints.
    """
    values, scores = _validated(values, scores)
    peak_index = scores.index(max(scores))
    if peak_index <= 1:
        return values[peak_index]

    prefix = scores[: peak_index + 1]
    low = min(prefix)
    high = max(prefix)
    if high == low:
        return values[0]

    distances = []
    for index, score in enumerate(prefix):
        x_normalized = index / peak_index
        y_normalized = (score - low) / (high - low)
        distances.append(y_normalized - x_normalized)
    maximum_distance = max(distances)
    if maximum_distance <= 0.0:
        return values[peak_index]
    return values[distances.index(maximum_distance)]
