"""Reject excess work and structural leakage in the registered controls."""

import pytest

from scripts.orion_controls import fit


def test_counts_exhausted_and_invalid():
    empty = fit.narrow({"tag": "refit3", "audits": [], "calls": 0})
    assert empty["audits"] == empty["calls"] == 0
    with pytest.raises(ValueError, match="budget"):
        fit.narrow(empty | {"calls": 37})
    with pytest.raises(ValueError, match="budget"):
        fit.narrow(empty | {"audits": 4})
    with pytest.raises(ValueError, match="Unknown"):
        fit.solver("other")


def test_allocation():
    refit = fit.narrow({"tag": "refit", "calls": 36, "audits": 3})
    slots = [refit | {"tag": f"refit{i}"} for i in range(18)]
    base = {"rule": {"model": {"terms": []}}, "eligible": True, "slots": slots}
    fit.verify("refit", base)
    with pytest.raises(ValueError, match="allocation"):
        fit.verify("unprotected", base)
    with pytest.raises(ValueError, match="allocation"):
        fit.verify("refit", base | {"slots": [*slots, refit | {"tag": "route0"}]})
    with pytest.raises(ValueError, match="structural"):
        fit.verify("refit", base | {"rule": base["rule"] | {"route": {"kind": "lag"}}})
    with pytest.raises(ValueError, match="feature pass"):
        fit.verify("extra", base | {"details": {"groups": 5}})
