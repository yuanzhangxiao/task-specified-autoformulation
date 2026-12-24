"""Two analytic response models, changed units, repeated cues and missing validation."""

from itertools import product

import numpy as np
import pytest

from scripts.latent_predictions import dynamics, evaluate, lock, questions, selection


def synthetic(factor, sign, cue, constant=False):
    """Known response of a signed sensor readout to a light step."""
    tag = "external"
    labels = {"a": "output", "d": "stimulus"}
    task = {
        "binding": {"public": tag, "names": labels},
        "scales": {"output": factor, "stimulus": 1},
    }
    t = np.linspace(0, 10, 101)
    pulse = [0 if constant or x < 1 else 1 for x in t]
    event = {"time": t.tolist(), "inputs": {cue: pulse}}
    public = {"split": "train", "batch": {tag: [{"schedule": event}]}}
    route = {
        "role": {
            "driver": "stimulus",
            "recipient": "output",
            "quantity": "level",
            "sign": sign,
        },
        "case": "c",
        "item": {"time_constant": 1, "target": "a"},
    }
    models = {}
    for kind in dynamics.FAMILIES:
        v = [
            -3 + factor * dynamics.isolated(kind, "step", 1, max(x - 1, 0), sign)
            for x in t
        ]
        output = {
            "gap": 0.0,
            "params": [0, 0],
            "warnings": [],
            "curves": [{"a": v, "d": pulse}],
        }
        models[kind] = {"original": output, "fitted": output}
    mapping = {"j": {r: r + "-question" for r in questions.RIVALS}}
    records = {}
    for kind, key in mapping["j"].items():
        records[key] = []
        for seed, side in product((100, 101), (0, 1)):
            claim = "A_higher" if (sign == 1) == (side == 0) else "B_higher"
            if kind == "rescaled":
                claim = "same"
            ans = {
                "wave": "step",
                "amplitude": "one",
                "read_at": "half",
                "isolated": claim,
                "input": cue,
                "window": "early",
                "statistic": "mean",
                "event": "briefest",
                "field": claim,
            }
            records[key].append(
                {"status": "valid", "seed": seed, "side": side, "answer": ans}
            )
    return task, public, route, models, mapping, records


def select(data):
    task, public, route, models, mapping, records = data
    return selection.decide(
        {"tasks": {"c": task}},
        public,
        mapping,
        {"j": route},
        {"j": models},
        {"direct": records},
    )


def score(data, choices, winner, constant=False):
    task, public, route, models, _, _ = data
    row = models[winner]["fitted"]["curves"][0]
    truth = [
        {
            "trajectory_id": "truth",
            "targets": {"stimulus": row["d"], "output": row["a"]},
        }
    ]
    if constant:
        public = synthetic(1, 1, "u", True)[1] | {"split": "val"}
    return evaluate.panel(task, route, models, public, truth, choices, "j")


@pytest.mark.parametrize(
    ("factor", "sign", "cue"), [(1, 1, "u"), (2, -1, "distant"), (1e4, 1, "launch")]
)
def test_can_prefer_either_model_and_ignore_renaming(factor, sign, cue):
    data = synthetic(factor, sign, cue)
    choices = select(data)
    for truth in ("single", "serial", "saturating"):
        summary = score(data, choices, truth)
        learned = summary["contrasts"]["fitted"]
        for kind in ("serial", "saturating"):
            v = learned[kind]
            feature = v["choices"]["direct_verified"]
            # A gap > one tolerance can still give a unique local hit. Only
            # gaps > two tolerances guarantee disjoint intervals for all data.
            assert feature["gap"] > 0.05
            assert feature["disjoint"] == (kind == "saturating")
            if kind == "serial":
                assert feature["gap"] == pytest.approx(0.09623329601)
            if truth in (kind, "single"):
                label = "single" if truth == "single" else "rival"
                assert v["choices"]["direct_verified"]["status"] == label
                assert (
                    v["choices"]["all"]["status"] == v["all_targets"]["best"] == label
                )
            assert v["trials"]["direct"][0]["verdict"] == "correct"
        check = learned["rescaled"]
        assert check["choices"]["all"]["issue"] == "no_test"
        assert check["trials"]["direct"][0]["verdict"] == "equality"
        assert check["all_targets"]["practical"] == "same"
    assert select(data) == choices


def test_validation_never_replaces_a_missing_design_or_enters_selection(tmp_path):
    data = synthetic(1, 1, "u")
    choices = select(data)
    held = score(data, choices, "single", constant=True)
    rows = held["contrasts"]["fitted"]["saturating"]["choices"]
    assert rows["direct_verified"]["issue"] == rows["all"]["issue"] == "constant_input"
    with pytest.raises(ValueError):
        evaluate.observations({}, "test", {}, {"split": "test"})
    with pytest.raises(ValueError):
        lock.receipts(tmp_path, "design", {"primary": "s"})
    with pytest.raises(ValueError):
        selection.decide({}, {"split": "val"}, {}, {}, {}, {})
    with pytest.raises(ValueError):
        select((data[0], data[1] | {"split": "val"}, *data[2:]))


def test_protect_against_unsupported_role_and_numerical_failure():
    task, public, role, models, *rest = synthetic(1, 1, "u")
    with pytest.raises(ValueError, match="receiver"):
        selection.make_menu(
            role | {"role": role["role"] | {"recipient": "x"}}, task, public
        )
    models["serial"]["fitted"]["warnings"] = ["outside"]
    data = task, public, role, models, *rest
    result = score(data, select(data), "single")["contrasts"]["fitted"]["serial"]
    assert result["all_targets"]["best"] is None
    assert result["choices"]["direct_verified"]["issue"] == "no_test"
    assert result["trials"]["direct"][0]["issue"] == "numerical_or_domain"


def test_statistical_denominators_and_direction_transfer():
    from scripts.latent_predictions import tally

    data = synthetic(1, 1, "u")
    records = data[-1]
    choices = select(data)
    train = score(data, choices, "single")
    held = score(data, choices, "single", constant=True)
    a, b = [item["contrasts"]["fitted"]["serial"] for item in (train, held)]
    for policy in ("uniform", "four", "direct_verified", "all"):
        result = tally.transfer([(a, b)], policy)
        # The minimum in the first window coincides at the step start.
        usable = {"uniform": 11 / 12, "four": 1 - (1 / 12) ** 4}.get(policy, 1.0)
        assert result["train"] == pytest.approx(usable)
        assert result["absent"] == pytest.approx(usable)
        profile = tally.information([(a, b)], policy, 0)
        assert profile["measured"] == pytest.approx(usable if policy == "four" else 1)
    r = tally.paired_quality([(a, b)], "direct")
    assert r == {"checked": 4, "constant_input": 4}
    questions = records["serial-question"]
    attempts = []
    for d, grade in zip(
        questions,
        choices["replies"]["serial-question"]["controls"]["direct"],
        strict=True,
    ):
        attempts.append(d | {"seconds": 1, "tokens": 7, "isolated": grade})
    summary = tally.prompt_quality([{"attempts": {"direct": attempts}}], "direct")
    assert summary["isolated"]["correct"] == 4 and summary["tokens"] == 28
    assert summary["field_reversals"]["agree"] == 2
    assert summary["isolated_reversals"]["agree"] == 2
    b["choices"]["direct_verified"]["test"]["cue"] = "x"
    with pytest.raises(ValueError, match="Changed a decision"):
        tally.transfer([(a, b)], "direct_verified")


def illustration():
    """Prepare an all-synthetic report fixture, with one missing schedule."""
    from scripts.latent_hybrid import worker
    from scripts.latent_predictions import evidence, measurement, robust, tally

    task, public, route, models, mapping, records = synthetic(3, -1, "shutter")
    task["binding"]["formal"] = {"channels": [{"name": "output", "unit": "arbitrary"}]}
    for draws in records.values():
        for d in draws:
            d["answer"].update(
                {
                    "field_prediction": "signal </script><img src=x>",
                    "isolated_prediction": "Earlier negative effect of exposure.",
                }
            )
            d.update({"receipt": worker.digest(d), "seconds": 1.0, "tokens": 55})
    incomplete = {
        k: [d | {"status": "truncated", "answer": {}} for d in group]
        for k, group in records.items()
    }
    answers = {"direct": records, "primary": incomplete}
    method = {"tasks": {"c": task}}
    choices = selection.decide(
        method, public, mapping, {"j": route}, {"j": models}, answers
    )
    context = selection.make_menu(route, task, public)
    menu, _, sd = context
    from dataclasses import asdict

    scan = {"windows": [asdict(w) for w in menu.index]}
    for k in ("single", "serial", "saturating"):
        run = models[k]["fitted"]
        values = run["curves"][0]["a"]
        scan[k] = [
            {
                "params": [0.0, 0.0],
                "gap": 0.0,
                "nmse": 0.1,
                "values": [menu.value(w, values) for w in menu.index],
            }
        ]
    rules = {}
    for k in ("serial", "saturating"):
        rules[k] = robust.rules(
            context,
            scan,
            k,
            models,
            choices["chosen"]["j"][k]["fitted"],
            choices["replies"][mapping["j"][k]]["controls"],
        )
    panel = {
        "name": "synthetic_optical_sensor",
        "role": route["role"],
        "panel": "optics",
        "sd": sd,
        "unit": "V",
        "extra": False,
        "document": "fixture",
        "item": route["item"] | {"direct_slope": -1},
        "questions": mapping["j"],
        "calibration": {"center": 0, "amplitude": 1},
        "estimates": {
            k: {"params": [0.0, 0.0], "calls": 1, "status": 1, "at_boundary": False}
            if k != "rescaled"
            else None
            for k in models
        },
        "scores": {},
        "profile": [
            {
                "strength": k,
                "nmse": 0.1 * k,
                "winner": not k,
                "warnings": [],
                "fit_status": 1,
                "calls": 1,
            }
            for k in (0, 1)
        ],
        "sensitivity": rules,
        "replay": {},
        "original_gap": 0,
        "equivalence": {
            s: dict.fromkeys(("original", "fitted"), 0.0) for s in evaluate.SPLITS
        },
    }
    plots = {"j": {}}
    for split, truth in (("train", "serial"), ("val", "single")):
        values = models[truth]["fitted"]["curves"][0]
        req = (
            public
            if split == "train"
            else synthetic(3, -1, "shutter", True)[1] | {"split": "val"}
        )
        ctx = selection.make_menu(route, task, req)
        rows = [
            req["batch"]["external"][0]["schedule"]
            | {
                "trajectory_id": "sample",
                "targets": {"stimulus": values["d"], "output": values["a"]},
            }
        ]
        panel["scores"][split] = evaluate.panel(
            task, route, models, req, rows, choices, "j"
        )
        panel["replay"][split] = evidence.protected(ctx, models, rules, rows, "output")
        plots["j"][split] = evidence.trajectories(route, rows, models)
    panel["witnesses"] = evidence.witnesses(panel["scores"]["train"], scan, sd)
    book = {
        "fixture": True,
        "tolerances": list(measurement.TOLERANCES),
        "primary": measurement.PRIMARY,
        "refs": {"source": "synthetic"},
        "questions": evidence.experiments(choices, answers),
        "panels": {"j": panel},
    }
    return book | {"counts": tally.totals(book)}, plots


def test_review_uses_public_labels_and_escapes_generated_prose():
    from scripts.latent_predictions import publish

    book, plots = illustration()
    assert len(book["questions"]) == 3
    assert (
        book["counts"]["serial"]["frozen"]["fitted"]["train"]["choices"][
            "direct_verified"
        ]["rival"]
        == 1
    )
    raw = publish.safe_json(book)
    assert "<img" not in raw and "</script>" not in raw
    selected, uses = publish.tables(book)
    assert len(selected) == len(evaluate.SPLITS) * (3 * 2 * 5 + 2 * 3)
    assert len(uses) == 3 * 2 * 2 * 2 * 4
    assert "<img" not in publish.csv_file(uses)
    assert publish.csv_file([{"m": " +2"}]).endswith("' +2\n")
    assert len(plots["j"]["train"][0]["time"]) == 101


def proposal_fixture():
    from scripts.latent_predictions import challenge_score, composition, signatures

    task, public, route, models, _, _ = synthetic(3, -1, "shutter")
    a = models["serial"]["fitted"]
    values = a["curves"][0]
    alt = values | {"a": [(v + 3) / 2 - 3 for v in values["a"]]}
    models[composition.FAMILY] = {"fitted": a | {"curves": [alt]}}
    mapping = {"j": "packet"}

    def entry(k):
        return signatures.signature(k) | {"name": k, "assumption": "Test model only."}

    pair = {"A": entry("single"), "B": entry("serial")}
    multiple = {"A": pair["A"] | {"doubling": "unknown"}, "B": pair["B"]}
    responses = [
        {
            "mode": m,
            "seed": s,
            "status": "valid",
            "pair": multiple if m == "direct" else pair,
            "receipt": "example",
            "tokens": 24,
            "seconds": 1.0,
        }
        for m, s in product(("primary", "direct"), (100, 101))
    ]
    choices = signatures.choose(
        {"j": route},
        {"tasks": {"c": task}},
        public,
        {"j": models},
        {"mapping": mapping},
        {"packet": responses},
    )
    data = {
        "train": (public, models),
        "val": (synthetic(3, -1, "shutter", True)[1] | {"split": "val"}, models),
    }
    truth = {
        "train": [
            {
                "targets": {"stimulus": values["d"], "output": values["a"]},
                "trajectory_id": "sample",
            }
        ]
    }
    truth["val"] = truth["train"]
    outcome, traces = challenge_score.panel(
        route, task, choices["choices"]["j"], data, truth
    )
    book = {
        "refs": {"source": "fixture"},
        "mapping": mapping,
        "prompts": {
            "packet": [
                r | {"check": v}
                for r, v in zip(responses, choices["attempts"]["packet"], strict=True)
            ]
        },
    }
    results = {"j": outcome | {"extra": False, "fit": {"calls": 1, "status": 1}}}
    return book | {
        "results": results,
        "counts": challenge_score.count(book, results),
    }, {"j": traces}


def test_measurements_remain_distinct_from_proposals_and_missing_events():
    book, traces = proposal_fixture()
    counts = book["counts"]["combined"]
    assert counts["either"]["proposals"] == 4 and counts["either"]["route_pairs"] == 2
    assert counts["primary"]["route_pairs"] == 1 and counts["primary"]["covered"] == 1
    assert (
        counts["complete"]["route_pairs"] == 6 and counts["complete"]["proposals"] == 0
    )
    assert counts["direct"]["val"] == {"constant_input": 1}
    assert traces["j"]["train"][0][0] == -3.0
    for q in book["prompts"]["packet"]:
        r = book["results"]["j"]["pairs"][q["check"]["tag"]]
        if q["mode"] == "primary":
            assert r["train"]["match"] == "left" and r["train"]["separation"] > 0.05
            assert r["all_targets"]["train"]["best"] == "left"
        else:
            # Unknown dose dependence adds another plausible member. A smaller
            # positive gap survives but both sets are within the 0.05 band.
            assert r["train"]["match"] == "both" and 0 < r["train"]["separation"] < 0.05
            assert r["train"]["sensitivity"][0] == "right"
            assert r["all_targets"]["train"]["best"] == "right"
        assert not r["train"]["issue"]


def test_validation_ranking_cannot_change_training_selection():
    from scripts.latent_predictions import challenge_score

    def f(n):
        return {"nmse": n, "warnings": []}

    data = {
        "train": {"serial": f(0.01), "single": f(0.02), "saturating": f(0.03)},
        "val": {"serial": f(0.8), "single": f(0.03), "saturating": f(0.9)},
    }
    row = challenge_score.compare("saturating+single|serial", data)
    assert row["selected"][0] == "single" and row["val"]["best"] == "left"
    data["val"]["saturating"] = f(0.0001)
    moved = challenge_score.compare("saturating+single|serial", data)
    assert row["selected"] == moved["selected"] and row["val"] == moved["val"]


def test_joint_report_preserves_pair_orientation_and_sealed_inputs(tmp_path):
    from scripts.formal_evaluation import identity as ids
    from scripts.latent_predictions import publish

    base, plots = illustration()
    early, extra = proposal_fixture()
    records = list(publish.proposed(early, base))
    assert len(records) == 4
    assert records[0]["train_match"] == "B"
    assert records[2]["train_match"] == "both"
    assert records[2]["val_issue"] == "constant_input"
    report = tmp_path / "review"
    report.mkdir()
    base["refs"]["scores"] = "test-scores"
    early["refs"]["primary"] = "test-scores"
    for book, curves, name, key in [
        (base, plots, "traces", "curves"),
        (early, extra, "combination", "traces"),
    ]:
        book["curves"] = ids.write(
            report / (name + ".json"), {"refs": book["refs"], key: curves}
        )[ids.DIGEST]
    ref = ids.write(report / "data.json", base)[ids.DIGEST]
    second = ids.write(report / "hypotheses.json", early)[ids.DIGEST]
    publish.publish(tmp_path, ref, second)
    prior = ids.sha(report / "REPORT.html")
    publish.publish(tmp_path, ref, second)
    assert prior == ids.sha(report / "REPORT.html")
    page = (report / "REPORT.html").read_text()
    assert "<img src=x>" not in page and "__EXPERIMENT_DATA__" not in page
    with pytest.raises(ValueError):
        publish.publish(tmp_path, second, ref)
