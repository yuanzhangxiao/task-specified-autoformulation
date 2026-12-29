"""Compare the content of two files that two computers made with the same code.

The numbers are then the same except for their last digits, and those are enough to
change every digest. So the content is compared: names, texts and the size of every list
have to be equal, and numbers may differ by ``LIMIT`` at most, relative to the largest
number of their curve. Between a Mac and Linux, and between two matrix libraries on one
Mac, no true answer differed by more than 3e-13. The limit is far above that and far
below anything that could matter for a score.

A curve that is exactly zero on one computer can be 5e-17 on another. For such curves
``floor`` is the smallest size to which a difference is compared. A table that is made
again from the same files needs none.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from math import inf

import numpy as np

LIMIT = 1e-9
CURVES = 1e-3  # a floor far below the size of every output, so 1e-12 is no difference
Found = tuple[float, list[str]]  # the largest difference, and the places beyond LIMIT


def _numeric(values: object) -> bool:
    items = values if isinstance(values, list) else [values]
    return bool(items) and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in items
    )


def _curves(ours: list, theirs: list, place: str, floor: float) -> Found:
    if ours == theirs:  # also two infinite errors
        return 0.0, []
    a, b = np.asarray(ours, float), np.asarray(theirs, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return inf, [place]
    size = max(np.abs(a).max(), np.abs(b).max(), floor)
    gap = float(np.abs(a - b).max() / size)
    return gap, [place] if gap > LIMIT else []


def compare(
    ours: object,
    theirs: object,
    skip: Collection[str] = (),
    place: str = "",
    floor: float = 0.0,
) -> Found:
    """How far two contents differ, without the fields that ``skip`` names."""
    if isinstance(ours, Mapping) and isinstance(theirs, Mapping):
        if ours.keys() != theirs.keys():
            return inf, [f"{place} (other fields)".strip()]
        pairs = [(k, ours[k], theirs[k]) for k in ours if k not in skip]
    elif isinstance(ours, list) and isinstance(theirs, list):
        if len(ours) != len(theirs):
            return inf, [f"{place} (another length)".strip()]
        if _numeric(ours) and _numeric(theirs):
            return _curves(ours, theirs, place, floor)
        pairs = [(i, a, b) for i, (a, b) in enumerate(zip(ours, theirs, strict=True))]
    elif _numeric(ours) and _numeric(theirs):
        return _curves([ours], [theirs], place, floor)
    elif type(ours) is type(theirs) and ours == theirs:
        return 0.0, []
    else:
        return inf, [place]
    parts = [
        compare(a, b, skip, f"{place}/{k}".lstrip("/"), floor) for k, a, b in pairs
    ]
    largest = max((gap for gap, _ in parts), default=0.0)
    return largest, [p for _, places in parts for p in places]
