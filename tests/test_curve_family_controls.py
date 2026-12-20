"""Independent training replay and positive controls for suggested families."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.curve_families import (
    continuation,
    fit,
    parents,
    positive,
    review,
    run,
    search,
)

pytest.importorskip("casadi")


@pytest.mark.parametrize(
    ("truth", "family", "gain", "scale"),
    [
        ("product", "X*Y", 0.9, 1),
        ("attenuation", "X/(1+Y**2)", 0.4, 3),
        ("oscillation", "sin(X)*exp(-Y**2)", 0.7, 3),
    ],
)
def test_control_selects_argument_order_scale_and_coefficient(
    truth, family, gain, scale
):
    box = positive.make(truth)
    case = box["case"]
    assert case["contract"]["mode"] == "system"
    assert truth not in json.dumps(case)
    assert "thermal" not in case["prompt"]
    e = parents.engine(case, case["spec"])
    pool = search.menu(box["slots"], search.families("proposed", 0, positive.SUPPLIED))
    chosen = search.rank(e, pool, set())["chosen"]
    assert chosen["family"] == family and chosen["scale"] == scale
    assert chosen["arguments"] == ["u", "v"]
    child, key = search.append(case["spec"], "y", chosen["expression"])
    ref = fit.reference(case)["report"]
    outcome = fit.attempt(case, child, ref, ref, 0, lambda _, fn: fn())
    assert outcome["status"] == "improved" and len(outcome["trials"]) == 2
    pred = outcome["model"]
    assert pred["formula"]["parameters"][key] == pytest.approx(gain, abs=2e-4)
    unseen, _ = positive.simulate(truth, 2003, 4)
    assert positive.score(pred, unseen, ref["fit"]["scales"]["y"]) < 2e-7


def test_no_new_direction_for_linear_control(tmp_path):
    box = positive.make("linear")
    reference = fit.reference(box["case"])
    result = run.matched(
        tmp_path, "sample", box, reference, "proposed", {"forms": positive.SUPPLIED}
    )
    assert result["edits"] == []
    assert result["selected"] == box["case"]["spec"]
    folder = tmp_path / "linear"
    (folder / "supplied").mkdir(parents=True)
    sealed_write(folder / "reference.json", {"value": reference})
    sealed_write(folder / "supplied" / "result.json", {"value": result})
    assert continuation.compare(tmp_path, tmp_path, "linear", "pin") == {
        "status": "no addition"
    }


def test_curve_replay_rejects_changed_inputs_outputs_and_scores():
    c = positive.make("attenuation")["case"]
    r = fit.reference(c)
    curves, scores = r["curves"], r["scores"]
    check = review.replay(c, c["spec"], curves, scores)
    assert check["masked_replays"] == len(c["rows"])
    assert check["nmse16"] == pytest.approx(scores["nmse"], rel=1e-6)
    with pytest.raises(ValueError, match="normalization"):
        review.replay(c, c["spec"], curves, scores | {"nmse": 0.0})
    broken = deepcopy(curves)
    broken[0]["predicted"]["y"][3] += 0.25
    with pytest.raises(ValueError, match="masking"):
        review.replay(c, c["spec"], broken, scores)
    with pytest.raises(ValueError, match="alignment"):
        review.replay(c, c["spec"], list(reversed(curves)), scores)
    with pytest.raises(ValueError, match="graph"):
        review.replay(c, {"graph": {}}, curves, scores)


def test_display_treats_text_as_inert_data():
    value = {"name": "</script><img src=x>"}
    page = review.render(value)
    assert value["name"] not in page
    assert json.loads(page.split('id="dataset">')[1].split("</script>")[0]) == value
    with pytest.raises(ValueError):
        review.render({"score": float("nan")})


def test_blind_requests_hide_generators_and_compare_the_same_donors(
    tmp_path, monkeypatch
):
    from scripts.curve_families import blind
    from tests.test_prompt_20b_transport import reply
    from tests.test_prompt_20b_transport import run as fake_worker

    monkeypatch.setattr(blind, "_code", lambda: {"fixture": "test"})
    index = blind.stage(tmp_path)
    assert len(index["tasks"]) == 4
    assert blind.stage(tmp_path) == index
    plan = json.loads((tmp_path / "20b/generate.json").read_text())
    assert len(plan["requests"]) == 4
    for req in plan["requests"].values():
        prompt = req["messages"][-1]["content"]
        assert all(name not in prompt for name in positive.TRUTHS)
        assert all(form not in prompt for form in positive.SUPPLIED)
        assert json.loads(prompt)["training_evidence"]["events"] == 10
    with pytest.raises(ValueError, match="Incomplete"):
        blind.score(tmp_path)
    donor = index["tasks"]["attenuation"]["label"]

    def respond(_, b):
        shape = "X/(1+Y**2)" if b == plan["requests"][donor] else "y"
        return reply(b, json.dumps({"first": shape, "second": "X/Y", "third": "1"}))

    fake_worker(tmp_path / "20b", respond)
    first = blind.score(tmp_path)
    assert first["donors"][donor]["forms"] == ["X/(1+Y**2)"]
    assert first["cases"]["attenuation"][donor]["fresh"] < 1e-8
    for row in first["cases"].values():
        assert len(row) == 4 and sum(v["own"] for v in row.values()) == 1
        assert len({v["fresh"] for k, v in row.items() if k != donor}) == 1
        assert all(v["solves"] == 0 for k, v in row.items() if k != donor)
    monkeypatch.setattr(run, "matched", lambda *a: pytest.fail("reused fit"))
    assert blind.score(tmp_path) == first


def test_extra_fit_uses_the_prefix_and_keeps_a_rejected_refit(tmp_path, monkeypatch):
    box = positive.make("product")
    ref = fit.reference(box["case"])
    saved = deepcopy(box)
    final = run.matched(
        tmp_path, "example", box, ref, "proposed", {"forms": list(positive.SUPPLIED)}
    )
    assert len(final["edits"]) >= 1
    scratch = tmp_path / "postfit"
    scratch.mkdir()
    got = continuation._compare(box, scratch, tmp_path, ref, final, "check", "product")
    assert got["shared_additions"] == len(final["edits"]) - 1
    assert got["fits"] == 2
    assert got["extension_train"] == final["scores"]["nmse"]
    assert got["refit_train"] <= got["prefix_train"]
    assert got["extension_fresh"] < 1e-7
    assert box == saved
    monkeypatch.setattr(fit, "attempt", lambda *a: pytest.fail("repeated fit"))
    assert (
        continuation._compare(box, scratch, tmp_path, ref, final, "check", "product")
        == got
    )
    with pytest.raises(ValueError, match="Invalid prefix"):
        continuation._compare(
            box, scratch, tmp_path, ref, final | {"scores": {"nmse": 1e9}}, "check"
        )


def test_group_identical_arrays_by_role_only():
    rows, _ = positive.simulate("linear", 401, 2)
    renamed = deepcopy(rows)
    for e in renamed:
        e["inputs"] = {"alpha": e["inputs"]["v"], "beta": e["inputs"]["u"]}
    assert review.panel(rows) == review.panel(renamed)
    moved = deepcopy(renamed)
    for e in moved:
        e["auxiliaries"]["alpha"] = e["inputs"].pop("alpha")
    assert review.panel(moved) != review.panel(rows)
    rows[0]["targets"]["y"][2] += 1e-12
    assert review.panel(rows) != review.panel(renamed)


def test_offline_end_to_end_with_one_mocked_reply(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from autoformalism.rebuttal.prefit_replay import sealed_read
    from autoformalism.staged_topology import content_hash
    from scripts import prompt_20b_transport as transport
    from scripts.curve_families import ablation, prepare
    from scripts.graph_release import locks
    from tests.test_prompt_20b_transport import reply
    from tests.test_prompt_20b_transport import run as fake_worker

    # Use a temporary synthetic fixture in place of the portfolio of real parents.
    monkeypatch.setattr(prepare, "identity", lambda: {"fixture": True})
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(continuation, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(ablation, "ProcessPoolExecutor", ThreadPoolExecutor)
    box = positive.make("attenuation")
    key = content_hash(box)
    folder = tmp_path / "parents" / key
    folder.mkdir(parents=True)
    pin = locks.pin(tmp_path, {}, prepare.identity())
    case = sealed_write(folder / "case.json", {"value": box | {"status": "eligible"}})
    entry = {
        "public": key,
        "label": "e00",
        "snapshot": case["artifact_sha256"],
        "status": "eligible",
    }
    request = prepare.request(box["case"], box["patterns"])
    batch = transport.prepare(tmp_path / "20b", {"e00": request}, keep_order=True)
    sealed_write(
        tmp_path / "index.json",
        {"plan": pin, "tasks": {"example": entry}, "batch": content_hash(batch)},
    )
    with pytest.raises(ValueError, match="Incomplete"):
        run.run(tmp_path, "generated")
    fake_worker(
        tmp_path / "20b",
        lambda _, b: reply(
            b, '{"first":"X/(1+Y**2)","second":"tanh(X+Y)","third":"X/Y"}'
        ),
    )
    for mode in ("controls", "generated"):
        receipt = run.run(tmp_path, mode)
        assert receipt == run.run(tmp_path, mode)
        continuation.on_models(tmp_path, mode)
    review.write(tmp_path, generated=True)
    output = tmp_path / "review-20b"
    audit = json.loads((output / "audit.json").read_text())
    assert audit["stats"]["proposed"]["mean"] < 1e-8
    assert audit["stats"]["proposed"]["masked_replays"] == 10
    assert audit["panels"] == [["e00"]]
    assert audit["nominations"] == {
        "accepted_slots": 2,
        "requests": 1,
        "usable_replies": 1,
        "new_bindings": 1,
        "retained_outside_menu": {"proposed": 1, "combined": 1},
    }
    page = (output / "REPORT.html").read_text()
    assert "A signed output responds" in page
    assert "What 20B receives" in page
    assert "Denominator" in audit["proposals"]["e00"]["slots"]["third"]
    assert (output / "REPORT.html").read_text().count("__FAMILY_DATA__") == 0
    assert len((output / "SCORES.csv").read_text().splitlines()) == 9
    subsets = ablation.experiment(tmp_path)
    assert len(subsets["menus"]) == 8
    assert subsets["menus"]["000"]["mean"] == audit["stats"]["small"]["mean"]
    assert subsets["menus"]["111"]["mean"] == audit["stats"]["three_shapes"]["mean"]
    for m in subsets["marginal"].values():
        assert m["same"] + m["higher"] + m["lower"] == 4
    monkeypatch.setattr(run, "matched", lambda *args: pytest.fail("refitted ablation"))
    assert ablation.experiment(tmp_path) == subsets
    parent = tmp_path / "controls" / "e00" / "reference.json"
    bad = sealed_read(parent)
    bad["plan"] = "another plan"
    parent.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        review.collect(tmp_path)


def test_matched_family_counts_and_repeated_measurements():
    from scripts.curve_families import ablation

    def panel(label, a):
        return {
            "panel": label,
            "baseline": 10.0,
            "policies": {
                k: {
                    "nmse": a + 2.0 - int(k[0]) + int(k[1]),
                    "fits": 6,
                    "calls": 30,
                    "screened": 140,
                }
                for k in ablation.MENUS
            },
        }

    cases = {"a": panel("one", 0.0), "b": panel("one", 0.0), "c": panel("two", 3.0)}
    values = ablation.summarize(cases)
    assert values["menus"]["000"]["mean"] == pytest.approx(3.0)
    assert values["menus"]["000"]["per_dataset"] == pytest.approx(3.5)
    x, y, z = search.CURVES
    assert values["marginal"][x]["lower"] == 12
    assert values["marginal"][y]["higher"] == 12
    assert values["marginal"][z]["same"] == 12
    del cases["b"]["policies"]["110"]
    with pytest.raises(ValueError, match="complete"):
        ablation.summarize(cases)
