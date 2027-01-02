"""A nested completion starts with the identical measured rollout."""

import numpy as np

from scripts.graph_completion import offers, parallel, trace
from scripts.information_revision import resolution
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer.surgery import Seed
from tests.test_protected_functions_routes import matched_problem


def test_unmasking_never_loses_the_warm_start():
    p, _, item = matched_problem()
    ev = Intervals(p.data)
    d = trace.diagnose(ev, item["model"])
    old = Seed.parent(item)
    seeds, stats = parallel.menu(p, ev, d, old)
    assert stats["ranked"] and 1 <= len(seeds) <= 12
    x = resolution.values(p.data, old)
    for v in seeds:
        offers.check_flow(p.data, v)
        assert not trace.diagnose(ev, v.seed.model).gaps
        np.testing.assert_allclose(resolution.values(p.data, v.seed), x, atol=1e-12)
    empty = trace.Diagnosis((), d.bounds)
    assert not parallel.menu(p, ev, empty, old)[0]
