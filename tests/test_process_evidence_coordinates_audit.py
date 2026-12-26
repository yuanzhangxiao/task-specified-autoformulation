"""A removable effect requires a transformation preserving the hidden starts."""

from dataclasses import asdict
from fractions import Fraction as F

import numpy as np
import pytest

from scripts.process_evidence import coordinates_audit as audit
from scripts.process_evidence.stocks import generate
from tests.test_process_evidence_coordinates import varying


def exact(arr):
    return tuple(F(int(x)) for x in arr)


def test_affine_criterion_with_changed_and_unchanged_starts():
    e = exact([1])
    assert audit.witness([e, e], e)["functional"] == ["1"]
    found = audit.witness([e, exact([-2])], e)
    assert found["rank"] == 1 and found["differences"] == [[1, "-1/3"]]
    v = [exact([3, 2, 4]), exact([3, 3, 5]), exact([4, 4, 5])]
    assert audit.witness(v, exact([1, 1, 0]))["removable"] is False
    w = audit.witness(v, exact([0, 0, -1]))
    ell = tuple(map(F, w["functional"]))
    # w=z-q ell(y-y0) leaves w0 invariant and cancels the specified q.
    assert len({audit.dot(ell, x) for x in v}) == 1
    assert audit.dot(ell, exact([0, 0, -1])) == 1
    for bad in ((), exact([0, 0, 0]), exact([1, 2]), (0.0, 0.0, 1.0)):
        with pytest.raises(ValueError):
            audit.witness(v, bad)


def test_exact_witness_agrees_with_small_integer_rank():
    rng = np.random.default_rng(727)
    for d in range(1, 7):
        for m in range(1, 8):
            for _ in range(6):
                starts = rng.integers(-4, 4, (m, d))
                p = rng.integers(-1, 2, d)
                if not p.any():
                    p[0] = 1
                delta = starts - starts[0]
                found = audit.witness(list(map(exact, starts)), exact(p))
                assert found["rank"] == np.linalg.matrix_rank(delta)
                assert found["removable"] == (
                    np.linalg.matrix_rank(np.vstack((delta, p))) > found["rank"]
                )
                assert (
                    audit.witness(list(map(exact, reversed(starts))), exact(p))[
                        "removable"
                    ]
                    == found["removable"]
                )


def test_shared_loss_application_requires_exact_initial_measurements():
    b, rows, d = varying()
    (_, m, p) = generate(b, d, "y1", ("u1",))[0][0]
    rec = {"option": {"model": asdict(m)}, "result": {"theta": [1.0] * len(p)}}
    assert audit.inspect(b, rec, d.info, rows, clean=False) == []
    chk = audit.inspect(b, rec, d.info, rows, clean=True)
    assert chk[0]["hidden"] == ["-1"] and not chk[0]["removable"]
    assert audit.inspect(b, rec, d.info, rows[:1], clean=True)[0]["removable"]
    rec["result"]["theta"][0] = 0.0
    assert audit.inspect(b, rec, d.info, rows, clean=True) == []
