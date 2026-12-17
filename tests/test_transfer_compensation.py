"""Training-only tests of paired evidence, nested protections and refitting."""

from copy import deepcopy

import pytest

from autoformalism.research import transfer_compensation as api
from tests.test_heat_compensation import study_compensation


@pytest.fixture(scope="module")
def heating():
    c, rows, sources = study_compensation()
    records = {}

    def capture(key, compute):
        records[key] = compute()
        return records[key]

    pool = api.recovery.run(c, rows, sources, checkpoint=capture)
    records.pop("pool")
    return c, rows, sources, pool, records


def evidence(pool):
    branches = {r["arm"]: r for r in pool["branches"]}
    receiver, donor = branches["boosted"], branches["exact"]
    swap = next(s for s in pool["swaps"] if s["receiver"] == receiver["checkpoint"])
    return deepcopy((receiver, donor, swap))


def test_condition_on_same_intervention_and_a_passing_receiver(heating):
    r, d, s = evidence(heating[3])
    d["upstream_responses"].reverse()
    findings = api.diagnose(r, d, s)
    assert len(findings) == 2
    assert all(x["worsened"] == ["peak", "waveform"] for x in findings)
    assert not any(x["lost_adequacy"] for x in findings)
    assert not api.diagnose(r, d, s | {"reasons": ["invalid"]})
    assert not api.diagnose(r | {"audited": []}, d, s)
    assert not api.diagnose(r, d, s | {"after": s["before"]})
    for after, before in zip(s["after"], s["before"], strict=True):
        after.update(peak=before["peak"] + 1e-7, waveform=before["waveform"])
    assert not api.diagnose(r, d, s)
    s["after"][0]["on"] = "train_999"
    with pytest.raises(ValueError, match="intervention pairs"):
        api.diagnose(r, d, s)


def test_upstream_tradeoff_does_not_count_as_dominance(heating):
    r, d, s = evidence(heating[3])
    for row in d["upstream_responses"]:
        row["waveform"] = 0.1
    assert api.diagnose(r, d, s) == []
    s["after"][0]["peak_time"] += 1
    with pytest.raises(ValueError, match="observed response"):
        api.diagnose(r, d, s)


def test_only_isolated_negative_log_rates_on_ancestral_path(heating):
    spec = deepcopy(heating[2]["heater"].spec)
    f = spec["formula"]
    eq = f["equations"]
    eq.update(
        coil="exp(cooling)*(1.5+efficiency*power-coil)",
        shield="exp(unrelated)*(coil-shield)",
    )
    f["parameters"].update(cooling=0.0, unrelated=0.0)
    free = set(f["parameters"])

    def rates(names):
        return api.joint.log_rates(spec, {"downstream": "room"}, names)

    assert rates(free) == ["cooling", "transport"]
    assert rates(free - {"cooling"}) == ["transport"]
    del f["parameters"]["unrelated"]
    free.remove("unrelated")
    eq["shield"] = "exp(cooling)*(coil-shield)"
    assert rates(free) == ["transport"]
    eq["shield"] = "(coil-shield)/5"
    eq["coil"] = "exp(cooling)*(1.5+efficiency*power+coil)"
    assert rates(free) == ["transport"]
    eq["coil"] = "exp(exp(cooling))*(1.5+efficiency*power-coil)"
    assert rates(free) == ["transport"]


def test_frozen_fold_and_provenance(heating):
    c, t, s, pool, records = heating
    with pytest.raises(ValueError, match="original training pool"):
        api.run(c, t[:-1], s, pool, records)
    with pytest.raises(ValueError, match="Changed recovery results"):
        api.run(c, t, s, pool, {})
    missing = deepcopy(pool)
    missing["sources"]["heater"]["policy"] = {"limit": 0.01}
    with pytest.raises(ValueError, match="Changed recovery references"):
        api.run(c, t, s, missing, records)
    r, d, swap = evidence(pool)
    with pytest.raises(ValueError, match="Unverified upstream"):
        api._problem(
            c, t, s, records[r["checkpoint"]], r, d, swap | {"changed": {"bias": 1.01}}
        )
    with pytest.raises(ValueError, match="Changed compensation menu"):
        api.run(*heating, checkpoint=lambda k, f: {})


def test_two_pulses_end_to_end_and_resume(heating, monkeypatch):
    journal = {}

    def captured(k, f):
        assert k not in journal
        journal[k] = f()
        return journal[k]

    first = api.run(*heating, checkpoint=captured)
    assert first["training_only"] and not first["promoted"]
    (review,) = first["reviews"]
    assert review["upstream_coordinates"] == ["efficiency"]
    assert review["private_log_rates"] == ["transport"]
    assert len(review["trials"]) == 10  # retime_joint adds no coordinates
    assert {"fixed_source", "local_joint", "preserve_nmse", "both_references"} <= set(
        review["passing"]
    )
    for trial in review["trials"]:
        assert trial["search"]["calls"] <= trial["budget"]
        if trial["status"] != "review_fit":
            continue
        assert trial["prior_checks_passed"] and trial["cut"]["passed"]
        assert not any(trial["lost"])
        assert trial["repeat_swap"]["status"] == "replayed"
        assert trial["repeat_swap"]["diagnostic_only"]
        if trial["mode"] == "fixed_source":
            assert trial["fit"]["parameters"]["efficiency"] == 1
            assert not trial["repeat_swap"]["changed"]
            assert trial["terminal_check"]["status"] == "review_fit"
        if trial["mode"] == "preserve_nmse":
            assert trial["nmse"] <= review["baseline_nmse"]
            assert trial["feature_goals"]["retime_joint"]
        if trial["mode"] == "both_references":
            assert trial["feature_goals"]["both_references"]
        for item, (p, w) in zip(trial["responses"], trial["goal"], strict=True):
            assert item["peak"] <= p and item["waveform"] <= w
    monkeypatch.setattr(
        api.joint.JointSearch, "run", lambda *a: pytest.fail("re-optimized")
    )
    assert first == api.run(*heating, checkpoint=lambda k, f: journal[k])
    shot = next(v for k, v in journal.items() if k != "conflicts" and v["parameters"])
    saved = shot["parameters"]["transport"]
    shot["parameters"]["transport"] = saved + 10
    with pytest.raises(ValueError, match="outside search bounds"):
        api.run(*heating, checkpoint=lambda k, f: journal[k])
    shot["parameters"]["transport"] = saved
    shot["parameters"]["efficiency"] = 1.03
    with pytest.raises(ValueError, match="Changed frozen"):
        api.run(*heating, checkpoint=lambda k, f: journal[k])
