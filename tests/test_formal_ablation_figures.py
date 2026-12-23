"""Post-score examples are defined by numerical outcomes, irrespective of names."""

from scripts.formal_ablations import figures


def _case(values):
    return {
        "tasks": {
            "case": {"events": [{"loss": dict(zip(("a", "b"), values, strict=True))}]}
        }
    }


def test_single_output_examples_and_absence_of_special_cases():
    arms = {"frozen": _case([0.03, 0.12]), "parent": _case([0.06, 0.1])}
    case = {"targets": ["a", "b"], "train": {"events": [], "contrasts": {"frozen": []}}}
    data = {"cases": {"case": case}, "analysis": {"val": {"arms": arms}}}
    minimum, maximum = figures.extremes(data)
    assert minimum[4] == "a" and maximum[4] == "b"
    assert figures.examples(data) == {}


def test_example_has_correct_direction_and_critical_event():
    trial = {"observed": 2, "predicted": 2, "ok": True, "tolerance": 1}
    d = {"high_time": trial}
    e = {"high_time": trial | {"predicted": 5, "ok": False}}
    row = {
        "criteria": {
            "frozen": {"Z": {"checks": d}},
            "unprotected": {"Z": {"checks": e}},
        }
    }
    link = {"driver": "P", "target": "Z", "off": "a", "on": "b", "mandatory": True}
    checks = {
        "frozen": [link | {"adequate": False, "rmse": 2}],
        "unprotected": [link | {"adequate": True, "rmse": 0.6}],
    }
    case = {"targets": ["Z"], "train": {"events": [row], "contrasts": checks}}
    example = figures.examples({"cases": {"random": case}})
    assert example["timing"] == ("random", 0, "Z", "high_time")
    assert example["response"][2]["adequate"]
