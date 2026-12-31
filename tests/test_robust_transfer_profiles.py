"""Read-only profile verifies the numerical floor, not the physical cause."""

from scripts.robust_transfer import profiles
from tests.test_protected_functions_routes import matched_problem


def test_binding_informative_history_has_a_positive_floor_without_physical_claim():
    p, _, old = matched_problem()
    audit = profiles.describe(p.data, old)
    assert audit["history"]["bound"] > 0 and audit["equations"]
    assert audit["size"][0] == len(old["model"]["hidden"])
    assert profiles.describe(p.data, None)["history"] is None
    assert (
        profiles.describe(p.data, None)["boundary"]["status"] == "no_differential_model"
    )
