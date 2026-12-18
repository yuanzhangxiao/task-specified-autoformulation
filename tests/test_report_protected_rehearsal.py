"""Keep the report tied to its locked forecasts and training contrasts."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_protected_rehearsal as report


def test_partial_panel_and_unbound_scores(tmp_path):
    splits = {"full": [], "first": ["train_a"], "second": ["train_b"]}
    case = {"splits": splits, "data": {"events": ["train_a", "train_b"]}}

    def save(path, **payload):
        return sealed_write(tmp_path / path, payload)["artifact_sha256"]

    plan = save(
        "plan.json",
        policy={"training_only": True, "limit": 0.1, "protected": True},
        construction={"cases": {"sample": case}},
    )
    routes = {"full": "abstain", "first": "warning", "second": "abstain"}
    choices = {
        f"sample/{f}": save(
            f"sample/{f}/choice.json",
            plan=plan,
            omitted=ids,
            route=routes[f],
            model={"status": "selected"} if f == "first" else None,
        )
        for f, ids in splits.items()
    }
    lock = save("locked.json", plan=plan, choices=choices)
    study = save("evaluation/plan.json", lock=lock)
    events = [
        {
            "event": "train_a",
            "route": "warning",
            "status": "forecast",
            "nmse": 0.02,
            "per_target": {"x": 0.02},
            "persistence": {"x": 0.2},
            "time": [0, 1],
            "observed": {"x": [1, 2]},
            "predicted": {"x": [1, 1.9]},
        },
        {"event": "train_b", "route": "abstain", "status": "abstained"},
    ]
    folds = {}
    for f, ids in splits.items():
        digest = save(
            f"evaluation/sample/{f}.json",
            study=study,
            choice=choices[f"sample/{f}"],
            rows=[e for e in events if e["event"] in ids],
            review=None,
        )
        folds[f] = {
            "evaluation": digest,
            "omitted": ids,
            "review": None,
            "route": routes[f],
        }
    decision = report.forecast_decision.summarize(events, False)
    save(
        "assessment.json",
        evaluation=study,
        training_only=True,
        cases={"sample": {"decision": decision, "folds": folds}},
    )
    html = report.render(tmp_path).read_text()
    assert "1/2</td><td>0</td><td>1</td><td>—</td><td>0.02" in html
    assert "Withheld" in html and "data:image/png;base64," in html
    (tmp_path / "evaluation/sample/first.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        report.render(tmp_path)
    assert (tmp_path / "REPORT.html").read_text() == html


def test_protected_evidence_and_changed_observations():
    trace = {
        "time": [1, 2, 3],
        "observed": [1, 2, 0],
        "predicted": [1, 2, 0],
        "peak_index": 1,
        "relative_rmse": 0.0,
    }
    trial = {
        "reference": trace,
        "pair": {"on": "high", "off": "low", "driver": "<input>", "target": "x"},
        "arms": [
            {"name": "edit", "passed": True, "starts": [{"trace": trace}], "best": 0}
        ],
    }
    effect = {
        "event": "high",
        "driver": "load",
        "target": "x",
        "sign": -1,
        "reference": 0.001,
        "retained": 0.0008,
        "ratio": 0.8,
    }
    start = {"training_nmse": 0.01, "terminal_matches": True, "violations": []}
    check = {
        "parent": "p",
        "form": "edit",
        "status": "protected_agreement",
        "reasons": [],
        "trace": trace,
        "effects": [effect],
        "stages": [
            {
                "steps": 8,
                "agreement": True,
                "calls": 50,
                "attempts": [start | {"start": i} for i in range(2)],
            }
        ],
    }
    choice = {"confirmation": check, "trials": {"p": trial}}
    html = report._revision(choice)
    assert "&lt;input&gt;" in html and "50 search calls" in html
    assert "Decrease" in html and "0.0008" in html and "80.00%" in html
    check["trace"] = trace | {"observed": [1, 3, 0]}
    with pytest.raises(ValueError, match="contrast"):
        report._revision(choice)


def test_shared_error_visible_even_when_difference_matches():
    curves = [
        {
            "event": name,
            "time": [0, 1, 2],
            "observed": {"x": [10, 10 + offset, 10 + offset]},
            "predicted": {"x": [10, 10 + offset, 6 + offset]},
        }
        for name, offset in (("train_up", 1), ("train_down", 0), ("train_other", 2))
    ]
    pair = {
        "on": "train_up",
        "off": "train_down",
        "target": "x",
        "start": 1,
        "peak_time": 1,
    }
    for row in curves:
        row["observed"]["other"] = [7, 7, 7]
        row["predicted"]["other"] = [7, 9 if row["event"] == "train_up" else 7, 7]
    trace = report.response_trials._trace(
        [r | {"trajectory_id": r["event"]} for r in curves], pair
    )
    assert trace["relative_rmse"] == 0
    choice = {
        "confirmation": {"parent": "model", "trace": trace},
        "trials": {"model": {"pair": pair}},
    }
    html = report._levels(choice, curves)
    assert html.count("<td>-4</td>") == 2
    assert "<td>other</td><td>0</td><td>2</td>" in html
    assert "Other fitted training trajectories" in html
    curves[0]["predicted"]["x"][-1] += 0.1
    with pytest.raises(ValueError, match="protected difference"):
        report._levels(choice, curves)
