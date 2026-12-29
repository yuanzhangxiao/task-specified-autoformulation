"""A nested check on noisy simulated training events with a hidden state."""

import numpy as np
import pytest

from scripts.function_arguments import numerical, rank
from scripts.function_arguments.evidence import Evidence
from scripts.shape_arguments import screen


def _response(commands):
    """Exact samples for dz/dt = command - z and dw/dt = z - w, both start at 0."""
    h = 0.4
    a = np.exp(-h)
    z = w = 0.0
    observations = []
    for u in commands:
        w = a * w + h * a * z + (1 - a - h * a) * u
        z = a * z + (1 - a) * u
        observations.append(w)
    return np.stack(observations)


def _panel():
    rng = np.random.default_rng(767)
    x, y = rng.uniform(-1, 1, (2, 48))
    knots = np.repeat(rng.integers(0, len(x), size=(8, 12)), 3, axis=1)
    g = np.repeat(np.arange(len(knots)), knots.shape[1])
    p = np.vstack([_response(np.eye(len(x))[row]) for row in knots])
    n = p @ np.column_stack([np.ones_like(x), x, y])
    return x, y, g, p, n, rng.normal(0, 0.025, len(g))


def _predict(p, n, r, fit, addition=None):
    a = n if addition is None else np.column_stack((n, p @ addition))
    weights = np.linalg.lstsq(a[fit], r[fit], rcond=None)[0]
    return np.sum((a[~fit] @ weights - r[~fit]) ** 2)


def _nested(law):
    """Use identical operations and one refit per arm on each outer split."""
    x, y, g, p, n, noise = _panel()
    r = n @ [0.2, 0.7, -0.3] + p @ law(x, y) + noise
    # Same grid as the ranker, with just weighted sum and product available.
    fixed = np.vstack(
        [np.sin(a * x + b * y) for a, b in screen.grid(screen.SUM)]
        + [np.sin(a * x * y) for (a,) in screen.grid(screen.PRODUCT)]
    )
    losses = np.zeros(3)
    for event in np.unique(g):
        fit = g != event
        args = r[fit], n[fit], g[fit], p[fit]
        s = Evidence.make(len(x), *args).scores(fixed)
        good = (s.score > 1e-12) & (s.improved >= 2) & ~s.redundant & ~s.unsupported
        old = fixed[np.argmax(np.where(good, s.score, -1))] if good.any() else None
        output = rank(["sin(T)"], x, y, *args[:3], projection=args[3], limit=1)[
            "ranked"
        ]
        new = numerical(output[0]["term"], x, y) if output else None
        losses += [_predict(p, n, r, fit, v) for v in [None, old, new]]
    return 1 - losses[1:] / losses[0]


@pytest.mark.parametrize(
    "law, kind",
    [
        (lambda x, y: np.sin(2.15 * x - 1.3 * y + 2.4 * x * y), "interaction"),
        (lambda x, y: np.sin(2.6 * x / (1 + 2.7**2 * y**2)), "ratio"),
        (lambda x, y: np.sin(2.1 * x * y), "product"),
        (lambda x, y: np.zeros_like(x), "noise"),
    ],
)
def test_omitted_event_never_selects_its_argument(law, kind):
    fixed, ranked = _nested(law)
    print(kind, fixed, ranked)
    if kind in {"ratio", "interaction"}:
        assert ranked > fixed + 0.1
    elif kind == "product":
        # The true scale lies between probes. Both menus approximate the law.
        assert min(ranked, fixed) > 0.95
    else:
        assert ranked < 0.05
