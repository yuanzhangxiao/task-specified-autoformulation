"""Forecast error, coverage and strata, with an invented study end to end."""

import csv
import json
import shutil
from statistics import fmean, pstdev

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import accuracy, grid, holdout, release
from autoformalism.benchmarks.expansion.accuracy import Fitting
from autoformalism.benchmarks.expansion.observe import thin
from autoformalism.benchmarks.expansion.submission import FORMAT, Contract, check
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from scripts.benchmark_expansion import evaluate, invented_example, package
from tests.expansion_runs import held, trained

CLOCK = [0.0, 1.0, 2.0]


def _row(y, z, u):
    targets = {"y": y, "z": z}
    return {"time": CLOCK, "targets": targets, "external_inputs": {"u": u}}


FIT = [
    _row([1.0, 3.0, 5.0], [0.0, 2.0, 4.0], [0.0, 1.0, 1.0]),
    _row([2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
]
TRUTH = {
    "inside": ({"y": [1.5, 2.0, 3.0], "z": [0.0, 1.0, 1.0]}, [0.0, 0.5, 1.0]),
    "new start": ({"y": [4.0, 4.0, 4.0], "z": [0.0, 1.0, 1.0]}, [0.0, 0.0, 0.0]),
    "new command": ({"y": [1.0, 2.0, 3.0], "z": [0.0, 1.0, 1.0]}, [0.0, 2.0, 2.0]),
}


def _records(submitted, system="s", primary=("y", "z"), fit=FIT):
    batch = [
        {
            "slot": k,
            "schedule": {
                "time": CLOCK,
                "initial": {c: v[0] for c, v in targets.items()},
                "inputs": {"u": u},
            },
        }
        for k, (targets, u) in TRUTH.items()
    ]
    answers = [{"slot": k, "event": k, "targets": t} for k, (t, _) in TRUTH.items()]
    starts = {r["slot"]: r["schedule"]["initial"] for r in batch}
    contract = Contract(
        dict.fromkeys(starts, np.array(CLOCK)),
        starts,
        {"y": "positive", "z": "unspecified"},
    )
    return accuracy.system_records(
        system,
        answers,
        {"batch": batch},
        check(contract, submitted),
        Fitting.from_rows(fit),
        primary,
    )


def _shifted(by=1.0):
    """Every reading after the start is wrong by a constant; the start is right."""
    out = {}
    for name, (targets, _) in TRUTH.items():
        curves = {k: [v[0], *(x + by for x in v[1:])] for k, v in targets.items()}
        out[name] = {"time": CLOCK, "targets": curves}
    return out


# ------------------------------------------------------------------- the definition
def test_scale_includes_starts_and_the_error_does_not():
    fitting = Fitting.from_rows(FIT)
    sd = {
        "y": pstdev([1.0, 3.0, 5.0, 2.0, 2.0, 2.0]),
        "z": pstdev([0.0, 2.0, 4.0, 0.0, 0.0, 0.0]),
    }
    assert fitting.scales == pytest.approx(sd)
    rows = _records(_shifted())
    expected = fmean([1 / sd["y"] ** 2, 1 / sd["z"] ** 2])  # equal weight per output
    assert [r["nmse"] for r in rows] == pytest.approx([expected] * 3)
    assert rows[0]["per_output"]["y"] == pytest.approx(1 / sd["y"] ** 2)


def test_extra_sensors_are_reported_and_never_change_the_shared_outcome():
    both, shared = _records(_shifted()), _records(_shifted(), primary=("y",))
    assert shared[0]["nmse"] == both[0]["per_output"]["y"]
    assert shared[0]["extra_outputs"] == {"z": both[0]["per_output"]["z"]}


def test_start_and_command_novelty_are_two_flags():
    rows = {r["event"]: r for r in _records(_shifted())}
    flags = {k: (r["start_outside"], r["command_outside"]) for k, r in rows.items()}
    assert flags == {
        "inside": (False, False),
        "new start": (True, False),
        "new command": (False, True),
    }
    assert rows["new start"]["outside"] == {"start": ["y"], "command": []}


def test_an_error_beyond_the_number_range_is_infinite_and_never_drops_out():
    """It used to vanish: the mean was withheld and the pair was not compared."""
    curves = _shifted()
    curves["inside"]["targets"]["y"][2] = 1e200
    rows, other = _records(curves), _records(_shifted(50))
    assert rows[0]["status"] == "valid" and rows[0]["nmse"] == np.inf
    assert accuracy.summarize(rows)["all"]["nmse"] == np.inf
    found = accuracy.paired(rows, other)
    assert found["strata"]["all"]["pairs"] == 3
    assert found["strata"]["all"]["first_better"] == 2
    assert found["total_gain"] is None and found["largest"][0]["event"] == "inside"
    crossed = [other[0], rows[0] | {"event": other[1]["event"]}, other[2]]
    assert accuracy.paired(rows, crossed)["total_gain"] is None  # infinities cancel
    big = [r | {"nmse": 1.5e308} for r in other]
    assert accuracy.paired(_records(_shifted()), big)["total_gain"] is None
    assert accuracy.paired(rows, rows)["strata"]["all"]["ties"] == 3


def test_a_constant_output_has_no_scale_and_thinned_rows_are_refused():
    flat = [_row([1.0] * 3, r["targets"]["z"], [0.0] * 3) for r in FIT]
    assert Fitting.from_rows(flat).scales["y"] == 0.0
    nearly = [_row([1.0, 1.0, 1.0 + 2e-16], [0.0, 0.0, 1.0], [0.0] * 3)]
    assert Fitting.from_rows(nearly).scales["y"] == 0.0
    counts = accuracy.summarize(_records(_shifted(), fit=flat))["all"]
    assert (counts["valid"], counts["undefined"], counts["nmse"]) == (3, 3, None)
    forecast = check(
        Contract({"e": np.array(CLOCK)}, {"e": {"y": 1.0}}, {"y": "unspecified"}),
        {"e": {"time": CLOCK, "targets": {"y": [1.0, 1.0, 1.0]}}},
    ).events["e"]
    assert accuracy.errors({"y": [1.0] * 3}, forecast, {"y": 0.0}) == {"y": None}
    clean = package.clean_training(SYSTEMS["A1"], trained("A1"), "hard")
    sparse = thin(clean, 2).model_dump(mode="json")["rows"]
    with pytest.raises(ValueError, match="full clock"):
        Fitting.from_rows(sparse)


# --------------------------------------------------------------- means and coverage
def test_an_incomplete_mean_is_withheld_and_its_coverage_is_reported():
    failed = _shifted() | {"inside": {"failed": "solver"}}
    found = accuracy.summarize(_records(failed))
    assert found["all"]["nmse"] is None and found["all"]["raw_nmse"] is None
    assert (found["all"]["valid"], found["all"]["requested"]) == (2, 3)
    assert found["all"]["failed"] == 1
    assert found["start_inside"]["nmse"] is None  # the failed event belongs here
    assert found["start_outside"]["nmse"] is not None  # this stratum is complete


def test_an_impossible_curve_has_a_raw_error_but_no_score():
    curves = _shifted()
    curves["inside"]["targets"]["y"][2] = -1.0
    rows = _records(curves)
    assert rows[0]["status"] == "invalid" and rows[0]["nmse"] is None
    assert rows[0]["raw_nmse"] > 0
    found = accuracy.summarize(rows)["all"]
    assert found["nmse"] is None and found["raw_nmse"] is not None


def test_systems_and_then_families_have_equal_weight():
    rows = [*_records(_shifted(1), "a"), *_records(_shifted(2), "b")]
    rows += _records(_shifted(3), "c")
    found = accuracy.suite(rows, {"a": "f", "b": "f", "c": "g"})["suite"]["all"]
    one = _records(_shifted(1))[0]["nmse"]
    assert found["nmse"] == pytest.approx(one * fmean([1, 4, 9]))
    assert found["nmse_by_family"] == pytest.approx(one * fmean([2.5, 9]))
    broken = [*rows[:-1], rows[-1] | {"nmse": None, "status": "missing"}]
    found = accuracy.suite(broken, {"a": "f", "b": "f", "c": "g"})["suite"]["all"]
    assert found["nmse"] is None and found["nmse_by_family"] is None
    assert found["complete_systems"] == ["a", "b"] and found["valid"] == 8


def test_a_paired_comparison_shows_where_the_advantage_comes_from():
    good, bad = _records(_shifted(1)), _records(_shifted(2))
    bad[1]["nmse"] *= 100  # one extrapolated start carries nearly everything
    found = accuracy.paired(good, bad, top=1)
    assert found["strata"]["all"]["first_better"] == 3
    assert found["largest"][0]["event"] == "new start"
    share = found["strata"]["start_outside"]["share_of_total_gain"]
    assert share == pytest.approx(found["largest"][0]["share_of_total_gain"])
    assert share > 0.98
    assert accuracy.summarize(r for r in good) == accuracy.summarize(good)
    same = accuracy.paired(good, good)
    assert same["strata"]["all"]["ties"] == 3
    assert same["strata"]["all"]["share_of_total_gain"] is None
    with pytest.raises(ValueError, match="different requests"):
        accuracy.paired(good[:2], bad)


def test_pairs_and_systems_can_favour_different_methods():
    """Plain means follow the system with more pairs; both views are reported."""

    def rows(system, values):
        base = _records(_shifted(), system)
        return [r | {"nmse": v} for r, v in zip(base, values, strict=True)]

    first = [*rows("a", [1.0] * 3), *rows("b", [1.0] * 3)]
    second = [*rows("a", [1.5] * 3), *rows("b", [0.1, None, None])]
    found = accuracy.paired(first, second)["strata"]["all"]
    assert (found["pairs"], found["first_mean"]) == (4, 1.0)
    assert found["second_mean"] == pytest.approx(1.15)
    assert found["first_mean_by_system"] == 1.0
    assert found["second_mean_by_system"] == pytest.approx(0.8)


# --------------------------------------------------------------- the invented study
@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    invented_example.build(root)
    evaluate.score(root, root / "results")
    return root


def _table(study):
    with (study / "results" / "scores.csv").open(newline="") as stream:
        return {(r["method"], r["system"]): r for r in csv.DictReader(stream)}


def test_the_invented_study_reports_each_kind_of_submission(study):
    rows = _table(study)
    assert len(rows) == 4 * 3  # every method keeps a row for every system
    whole = {m: r for (m, s), r in rows.items() if s == "all systems"}
    assert {m: r["valid"] for m, r in whole.items()} == {
        "model": "8",
        "constant": "8",
        "model_with_failure": "7",
        "impossible_curve": "7",
    }
    assert whole["model"]["nmse"] and whole["constant"]["nmse"]
    assert (
        whole["model_with_failure"]["nmse"] == whole["impossible_curve"]["nmse"] == ""
    )
    assert whole["impossible_curve"]["raw_nmse"]
    assert not whole["model_with_failure"]["raw_nmse"]
    assert rows["model_with_failure", "tank"]["nmse"] == rows["model", "tank"]["nmse"]


def test_the_invented_numbers_follow_from_the_files_alone(study):
    """Recompute one mean with the standard library from the written files."""
    design = json.loads((study / "design.json").read_text())
    name = next(k for k, v in design.items() if v["system"] == "rod")
    train = read_seal(study / "packets" / name / "train.json")["rows"]
    answers = read_seal(study / "answers" / f"{name}.json")["answers"]
    path = study / "submissions" / "model" / f"{name}.json"
    events = json.loads(path.read_text())["events"]
    errors = []
    for a in answers:
        if not a["event"].startswith("test_"):
            continue
        parts = []
        for k, y in a["targets"].items():
            sd = pstdev([v for r in train for v in r["targets"][k]])
            p = events[a["slot"]]["targets"][k]
            pairs = zip(p[1:], y[1:], strict=True)
            parts.append(fmean(((i - j) / sd) ** 2 for i, j in pairs))
        errors.append(fmean(parts))
    assert float(_table(study)["model", "rod"]["nmse"]) == pytest.approx(fmean(errors))


def test_a_method_can_check_its_own_file(study, monkeypatch, capsys):
    design = json.loads((study / "design.json").read_text())
    name = next(k for k, v in design.items() if v["system"] == "tank")

    def run(method):
        monkeypatch.setattr(
            "sys.argv",
            [
                "x",
                "check",
                "--packet",
                f"{study}/packets/{name}",
                "--request",
                f"{study}/requests/{name}.json",
                "--submission",
                f"{study}/submissions/{method}/{name}.json",
            ],
        )
        with pytest.raises(SystemExit) as stop:
            evaluate.main()
        return stop.value.code, capsys.readouterr().out

    assert run("model")[0] == 0
    code, said = run("impossible_curve")
    assert code == 1 and "4 of 5 events are valid" in said
    assert "level starts at" in said and "is not positive" in said
    code, said = run("nobody")  # no file: every event is missing
    assert code == 1 and "0 of 5" in said
    path = study / "submissions" / "odd" / f"{name}.json"
    path.parent.mkdir()
    events = json.loads((study / "requests" / f"{name}.json").read_text())["value"]
    slot = events["batch"][0]["slot"]
    odd = {"format": FORMAT, "packet": name, "events": {slot: {"failed": "\ud83d"}}}
    path.write_text(json.dumps(odd))
    code, said = run("odd")
    shutil.rmtree(path.parent)
    assert code == 1 and "failed \\ud83d" in said


def _copy(study, tmp_path):
    root = tmp_path / "study"
    shutil.copytree(study, root)
    return root, json.loads((root / "design.json").read_text())


def test_a_study_with_repeated_systems_or_nothing_to_score_is_refused(study, tmp_path):
    root, design = _copy(study, tmp_path)
    first, second = design
    design[second]["system"] = design[first]["system"]
    (root / "design.json").write_text(json.dumps(design))
    with pytest.raises(ValueError, match="one packet per system"):
        evaluate.score(root, tmp_path / "out")
    design[second]["system"] = "other"
    (root / "design.json").write_text(json.dumps(design))
    path = root / "answers" / f"{second}.json"
    answers = read_seal(path)["answers"]
    path.unlink()
    seal(path, {"answers": [a | {"event": f"control_{a['event']}"} for a in answers]})
    with pytest.raises(ValueError, match="no event to score"):
        evaluate.score(root, tmp_path / "out")


def test_an_infinite_error_is_written_as_standard_json(study, tmp_path):
    root, design = _copy(study, tmp_path)
    name = next(k for k, v in design.items() if v["system"] == "tank")
    path = root / "submissions" / "model" / f"{name}.json"
    document = json.loads(path.read_text())
    for event in document["events"].values():
        event["targets"]["level"][-1] = 1e200
    path.write_text(json.dumps(document))
    rows = evaluate.score(root, tmp_path / "out")
    whole = {r["method"]: r["nmse"] for r in rows if r["system"] == "all systems"}
    assert whole["model"] == np.inf and np.isfinite(whole["constant"])

    def refuse(token):
        raise AssertionError(token)

    text = (tmp_path / "out" / "scores.json").read_text()
    scores = json.loads(text, parse_constant=refuse)["scores"]
    assert scores["model"]["suite"]["all"]["nmse"] == "inf"


def test_a_wrong_packet_or_noisy_scale_is_refused(study, tmp_path):
    design = json.loads((study / "design.json").read_text())
    a, b = design
    request = read_seal(study / "requests" / f"{a}.json")
    with pytest.raises(ValueError, match="another packet"):
        evaluate.contract(study / "packets" / b, request)
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"format": FORMAT, "packet": b, "events": {}}))
    found = evaluate.judge(study / "packets" / a, request, path)
    assert found.problems and not found.coverage()["valid"]


def test_real_packets_share_one_scale_across_noise_and_names(tmp_path):
    """The development schedule, two presentations of A7, and a forecast from truth."""
    system, rows = SYSTEMS["A7"], holdout.development(SYSTEMS["A7"])
    conditions = {c.name: c for c in grid.load()}
    names = ("A7_canonical_named_hard", "A7_canonical_named_hard_p05_r0")
    folders = [
        release.write_learner(
            tmp_path / "packets",
            package.learner_packet(conditions[n], trained("A7"), 3),
        ).name
        for n in names
    ]
    design = {}
    for label, folder in zip(("clean", "noisy"), folders, strict=True):
        ask, key = package.future_requests(
            system, held("A7"), rows, "test", "hard", "named", folder
        )
        seal(tmp_path / "requests" / f"{folder}.json", ask)
        seal(tmp_path / "answers" / f"{folder}.json", key)
        design[folder] = {
            "system": label,
            "family": system.family,
            "primary": list(system.hard),
            "clean_packet": folders[0],
        }
        clocks = {r["slot"]: r["schedule"]["time"] for r in ask["batch"]}
        events = {}
        for a in key["answers"]:
            curves = {
                k: [v[0], *(x + 0.01 for x in v[1:])] for k, v in a["targets"].items()
            }
            events[a["slot"]] = {"time": clocks[a["slot"]], "targets": curves}
        path = tmp_path / "submissions" / "near_truth" / f"{folder}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"format": FORMAT, "packet": folder, "events": events})
        )
    (tmp_path / "design.json").write_text(json.dumps(design))
    clean, noisy, _ = evaluate.score(tmp_path, tmp_path / "out")
    assert clean["valid"] == clean["requested"] == 6  # the six test events only
    assert clean["nmse"] == noisy["nmse"]
    sd = release.training_sd(system, trained("A7"))
    expected = fmean((0.01 / sd[k]) ** 2 for k in system.hard)
    assert clean["nmse"] == pytest.approx(expected)
    assert (clean["start_outside_events"], clean["command_outside_events"]) == (2, 2)
    design[folders[1]]["clean_packet"] = folders[1]
    (tmp_path / "design.json").write_text(json.dumps(design))
    with pytest.raises(ValueError, match="clean fitting events"):
        evaluate.score(tmp_path, tmp_path / "out")


def test_the_invented_study_names_no_benchmark_system(study):
    text = " ".join(p.read_text() for p in study.rglob("*.json"))
    for key, system in SYSTEMS.items():
        assert f'"{key}"' not in text and system.title not in text
        assert not any(f'"{k}"' in text for k in system.measurable if len(k) > 1)
    assert release.PROTOCOL not in text
