"""Check binding to the original model and archive, including failures."""

from types import SimpleNamespace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import cohort, partition


def test_supplement_is_bound_to_model_slots_and_previous_method(tmp_path):
    g = SimpleNamespace(labels={"trial": "anonymous"}, old={"models": {"trial": {}}})
    pin = ids.content_hash(partition.method("all"))
    ticket = partition.ticket(pin, "a", "trial", g)
    missing = partition.extract(g, "trial", {"status": "missing"})
    assert missing["status"] == "unresolved"
    r = cohort.receipt(tmp_path / "items", ticket, lambda: missing)
    m = ids.write(
        tmp_path / "manifest.json",
        {"method": pin, "tasks": {"a": {"trial": r[ids.DIGEST]}}},
    )

    def load(full="all"):
        return partition.load(tmp_path, full, m[ids.DIGEST], {"a": g})

    assert load()["a"]["trial"] == missing
    with pytest.raises(ValueError):
        load("other")
    g.old["models"]["other"] = {}
    with pytest.raises(ValueError):
        load()
