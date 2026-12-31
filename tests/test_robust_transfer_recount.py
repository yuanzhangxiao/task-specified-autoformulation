"""Accounting of mechanism loss when a finite numerical backup does the work."""

from copy import deepcopy

import pytest

from scripts.discovery_llm import protocol as p
from scripts.robust_transfer import backup, deploy, invariant, recount
from tests.test_robust_transfer_deploy import fixture


def test_recount_classifies_the_served_equation_and_checks_domains():
    problem, point, alt, ok, bad = fixture()
    t = problem.data
    q = {"a": ok, "b": bad}
    question = {
        "packet": "demo",
        "batch": [{"slot": k, "schedule": v} for k, v in q.items()],
    }
    numeric = invariant.train(t)
    args = "method", q, {"position": "nonnegative"}
    for mode, expected in (
        ("backup", "archived"),
        ("invariant", "numerical"),
        ("polish", "persistence"),
    ):
        policy = backup.package(problem, point, {"arms": {}}, mode, [alt], numeric)
        out, why = deploy.batch(t, "demo", policy, question)
        receipt = {"model": "pin", "responses": out, p.SEAL: "stamp"}
        row = {
            "model": "pin",
            "primary": policy["primary"],
            "formal": True,
            "replacements": backup.verify(policy),
        }
        log = {"model": "pin", "forecast": "stamp", "rejected": why}
        labels, batch, domains = args
        result = recount._extended(labels, receipt, batch, domains, row, log)
        assert recount.service(result["a"]) == "primary"
        assert recount.service(result["b"]) == expected
        changed = deepcopy(receipt)
        changed["responses"]["b"]["forecast"]["supported"] = True
        with pytest.raises(ValueError, match="history"):
            recount._extended(labels, changed, batch, domains, row, log)
        changed = deepcopy(receipt)
        changed["responses"]["b"]["forecast"]["curve"]["targets"]["position"][
            -1
        ] = -0.001
        with pytest.raises(ValueError, match="target"):
            recount._extended(labels, changed, batch, domains, row, log)
        with pytest.raises(ValueError, match="history"):
            recount._extended(
                labels,
                receipt,
                batch,
                domains,
                row,
                log | {"rejected": {"a": [], "b": []}},
            )


def test_unlisted_substitute_and_unknown_service_are_errors():
    with pytest.raises(ValueError, match="service"):
        recount.service({"curve": {"fallback": True}, "served": "ensemble"})
