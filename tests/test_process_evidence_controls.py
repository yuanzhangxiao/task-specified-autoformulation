"""Exercise the controls without real requests or any benchmark access."""

import numpy as np
import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.process_evidence import controls, examples


@pytest.mark.parametrize("case", examples.CASES)
def test_cases_have_no_shared_answers_or_drivers(case):
    b, bound = examples.contract(case)
    assert b.y == ("y1",) and bound["triggers"] == [case]
    old = examples.series(case, False)
    extra = examples.series(case, True)
    assert [inputs(r) for r in old] == [inputs(r) for r in extra]
    assert (
        np.max(
            np.abs(
                np.array(old[2]["targets"]["signal"]) - extra[2]["targets"]["signal"]
            )
        )
        > 0.001
    )
    for pattern in examples.NEW:
        q = examples.schedule(case, pattern)
        assert q not in [inputs(r) for r in old] and "targets" not in q
    with pytest.raises(ValueError):
        examples.schedule(case, ())


def test_control_validation():
    with pytest.raises(ValueError):
        examples.contract("custom")
    with pytest.raises(ValueError):
        controls.run(None, 0)
