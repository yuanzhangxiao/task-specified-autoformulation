"""The optimizer comparison changes local limits but cannot change final admission."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import alignment, run, search
from tests.test_protected_rehearsal_audit import solved


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_same_candidates_and_safeguards(tmp_path, monkeypatch, kind):
    source = tmp_path / "primary"
    dest = tmp_path / "alternate"
    source.mkdir()
    dest.mkdir()
    decision, _, _, study, _, _, proof = solved(source, monkeypatch, kind)
    decision["receipts"] = run.receipts(source)
    refs = alignment._anchors(source, decision)
    job = search.Search(study, dest, "control", decision["grid"])
    alt = alignment.compare(study, proof, decision, refs, job)
    assert alt["outcome"] == "graph_repaired"
    assert alt["metrics"]["agreement_sd"] < 1e-5
    assert alt["rule"]["route"]["kind"] == kind
    for group in ["focused", "route"]:
        costs = alt["effort"][group]
        assert alt["original"][group]["slots"] == costs["slots"]
        assert 0 < costs["calls"] <= 36 * costs["slots"]
    snapshots = run.receipts(dest)
    assert alt == alignment.compare(study, proof, decision, refs, job)
    assert run.receipts(dest) == snapshots
    changed = deepcopy(decision)
    changed["anchors"] = ["unknown-audit0"]
    with pytest.raises(ValueError, match="Unknown"):
        alignment._anchors(source, changed)
    altered = deepcopy(decision)
    altered["recovery"]["focus"]["predicted"] += 0.01
    with pytest.raises(ValueError, match="nomination"):
        alignment.compare(study, proof, altered, refs, job)
    changed_slot = deepcopy(alt["slots"][0])
    changed_slot.update(coords=[], log_span=[], steps=[])
    with pytest.raises(ValueError, match="coordinates"):
        alignment._fit(
            job,
            refs,
            decision["recovery"]["focus"],
            decision["recovery"]["refit"]["ranked"],
            changed_slot,
        )
