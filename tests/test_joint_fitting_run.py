"""The same training invitation may be shared without duplicating optimization."""

import json
from dataclasses import asdict, replace

import pytest

from scripts.feedback_paths import fit, integrate, nominate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_fitting import ledger, run
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


@pytest.fixture
def assignment(monkeypatch, tmp_path):
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        monkeypatch.setenv(k, "1")
    rows, model = oscillator()
    b = brief()
    data = integrate.Data.prepare(b, rows)
    r = fit.train(b, data, model, 0)
    entries = {}
    for name in ("r01", "j04"):
        spec = locks.plain(asdict(nominate.Option(name, model, 0)))
        entries[name] = ids.write(
            tmp_path / (name + ".json"),
            {
                "plan": "synthetic",
                "option": spec,
                "result": r,
            },
        )
    ledger._check_receipts(b, entries)
    return ledger.Assignment(
        "anonymous/full",
        b,
        data,
        ids.content_hash(rows),
        {"H": ["r01"], "J": ["j04"]},
        entries,
    )


def test_manifest_accounting_reuse_and_missing_files(tmp_path, assignment, monkeypatch):
    root = tmp_path / "control"
    a = assignment
    old = replace(a, records={"r01": a.records["r01"]}, rosters={"H": ["r01"]})
    first = run.collect([old], root, None)
    assert ids.read(root / "history.json", first)["joint"] is None
    monkeypatch.setattr(
        run.recovery, "detailed", lambda *_: pytest.fail("cache missed")
    )
    pin = run.collect([a], root, "sealed")
    assert pin == run.collect([a], root, "sealed", verify=True)
    assert pin == run.collect([a], root, "sealed")
    assert len(list((root / "usage").glob("*.json"))) == 1
    final = ids.read(root / "manifest.json", pin)
    assert len(final["physical"]) == 1
    records = {
        k: ids.read(root / a.key / (k + ".json"), v)
        for k, v in final["tasks"][a.key].items()
    }
    assert records["r01"]["base"] != records["j04"]["base"]
    assert records["r01"]["result"] == records["j04"]["result"]
    assert records["j04"]["physical"] == records["r01"]["physical"]
    with pytest.raises(ValueError, match="commitment"):
        run.collect([a], root, "different")
    dest = root / a.key / "j04.json"
    dest.unlink()
    with pytest.raises(FileNotFoundError):
        run.collect([a], root, "sealed", verify=True)
    assert pin == run.collect([a], root, "sealed")
    item = next((root / "physical").glob("*.json"))
    info = json.loads(item.read_text())
    info["result"]["loss"] = 222
    item.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="digest"):
        run.collect([a], root, "sealed")


def test_no_accidental_partial_arms_or_altered_inputs(assignment, tmp_path):
    with pytest.raises(ValueError, match="safe"):
        ledger._names(["x"] * 20)
    with pytest.raises(ValueError, match="safe"):
        ledger._names(["../x"] + [str(j) for j in range(19)])
    with pytest.raises(ValueError, match="full"):
        run.collect([replace(assignment, key="x/odd")], tmp_path, None)
    with pytest.raises(ValueError, match="invitation"):
        run.collect([replace(assignment, rosters={})], tmp_path, None)
    with pytest.raises(ValueError, match="sealed"):
        run.collect([assignment], tmp_path, "pin", verify=True)
    before = assignment.physical("j04")
    assert replace(assignment, binding="different").physical("j04") != before
    assignment.records["j04"]["option"]["start"] = 1
    assert before != assignment.physical("j04")


def test_unexpected_accounting_and_tampered_structure(assignment):
    a = assignment
    spec = a.records["r01"]
    model = run.graph.restore(a.brief, spec["option"]["model"])
    result, details = run.recovery.detailed(a.brief, a.data, model, 0, spec["result"])
    run._validate(spec["result"], result, details)
    with pytest.raises(ValueError, match="winning"):
        run._validate(spec["result"], result | {"loss": 10}, details)
    details["restart"]["stages"]["window"]["calls"] = 99
    with pytest.raises(ValueError, match="cost"):
        run._validate(spec["result"], result, details)
    spec["option"]["model"]["flows"][0]["factors"] = ["bad"]
    with pytest.raises(ValueError, match="unbound"):
        ledger._check_receipts(a.brief, a.records)


def test_second_arm_requires_an_external_pin_and_complete_slots(assignment, tmp_path):
    entry = assignment.records["j04"]
    slots = {f"j{i:02d}": entry[ids.DIGEST] for i in range(20)}
    path = tmp_path / "joint"
    for slot in slots:
        ids.write(
            path / f"{slot}.json", {k: v for k, v in entry.items() if k != ids.DIGEST}
        )
    pin = ids.write(path / "roster.json", {"trials": slots})[ids.DIGEST]
    assert list(ledger._joint(path, pin)) == list(slots)
    with pytest.raises(ValueError, match="commitment"):
        ledger._joint(path, "incorrect")
    with pytest.raises(ValueError, match="both"):
        ledger.load(None, path, None)
    (path / "j03.json").unlink()
    with pytest.raises(FileNotFoundError):
        ledger._joint(path, pin)
