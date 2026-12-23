"""Fabricated batches only. Use the production scorer as a test oracle."""

import json
from copy import deepcopy
from hashlib import sha256
from zipfile import ZipFile

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash as h
from scripts import orion_validation_audit as audit
from scripts.formal_evaluation import identity, score

S = "artifact_sha256"
TAG = h("artificial")
GRAPH = {"paths": "represented", "scientific_conclusion": "unresolved"}
LABELS = {
    "channel000001": "wave",
    "channel000002": "meter",
    "channel000003": "pulse",
    "channel000004": "side",
}
Y, Z, U, A = LABELS


def seal(body):
    return {**body, S: h(body)}


def make_inputs(root):
    """Separate synthetic training samples from the newly scheduled events."""
    folder = root / "training" / "instrument"
    folder.mkdir(parents=True)
    training = [
        {
            "time": [0.0, 1.0, 3.0],
            "trajectory_id": "train_000",
            "targets": {"wave": [4.0, 3.0, 5.0], "meter": [1.0, 2.0, 3.0]},
            "inputs": {"pulse": [0.0, 0.0, 1.0]},
            "auxiliaries": {"side": [0.0, 1.0, 1.0]},
            "covariates": {},
        }
    ]
    t = training[0]
    raw = {k: t[k] for k in ("time", "trajectory_id", "targets", "auxiliaries")}
    data = {
        "name": "train",
        "rows": [raw | {"external_inputs": t["inputs"], "fixed_covariates": {}}],
    }
    sig = sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (folder / "train.json").write_text(json.dumps({"sha256": sig, "value": data}))
    (folder / "proposer_prompt.txt").write_text("Artificial pulse sensor")
    draws = []
    for i in range(3):
        active = float(i == 1)
        draws.append(
            {
                "time": [0.0, 0.5, 2.0, 4.0],
                "trajectory_id": f"draw{i}",
                "targets": {
                    "wave": [4.0, 4.0, 4.0 + active, 4.0 + 2 * active],
                    "meter": [1.0, 2.0, 2.0 + active, 2.0],
                },
                "inputs": {"pulse": [0.0, active, active, 0.0]},
                "auxiliaries": {"side": [0.0, 0.0, active, active]},
                "covariates": {},
            }
        )
    return training, draws


def make_method(root, training):
    archive = root / "method" / "MODELS.zip"
    archive.parent.mkdir(parents=True)
    channels = [
        {
            "name": name,
            "domain": "positive" if code == Z else "unspecified",
            "role": {U: "external_inputs", A: "auxiliaries"}.get(code, "targets"),
        }
        for code, name in LABELS.items()
    ]
    sd = {k: float(np.std(v)) for k, v in training[0]["targets"].items()}
    base = TAG + "/base/"
    order = ["persistence"]
    plan = seal({"training_only": True, "config": {"public": TAG}})
    model = seal({"domains": {Y: "unspecified", Z: "positive"}, "measured_starts": [Y]})
    rec = seal(
        {
            "public": TAG,
            "order": order,
            "plan": plan[S],
            "constraints": h({}),
            "training_only": True,
            "models": {"persistence": model[S]},
            "reviews": {"persistence": GRAPH},
        }
    )
    primary = {"choice": "compact", "point": [0.5]}
    selection = seal(
        {
            "base": rec[S],
            "scales": {Y: sd["wave"], Z: sd["meter"]},
            "primary": primary,
            "graph": GRAPH,
        }
    )
    entry = {
        "public": TAG,
        "original": rec[S],
        "order": order,
        "selection": selection[S],
    }
    manifest = seal({"tasks": {"instrument": entry}})
    with ZipFile(archive, "w") as z:
        for name, value in {
            "manifest": manifest,
            TAG + "/selection": selection,
            base + "plan": plan,
            base + "constraints": seal({"plan": plan[S], "value": {}}),
            base + "models/persistence": model,
            base + "recommendation": rec,
        }.items():
            z.writestr(name + ".json", json.dumps(value))
    item = {
        **GRAPH,
        "binding": seal(
            {
                "public": TAG,
                "names": LABELS,
                "selection": selection[S],
                "formal": {"channels": channels},
            }
        ),
        "scales": sd,
        "training": h(training),
        "training_designs": h([audit.train.request(r) for r in training]),
        "document": sha256(b"Artificial pulse sensor").hexdigest(),
        "panel": audit.train.panel(training),
        "routes": [
            {
                "method": None,
                "choice": "compact",
                "model": h(primary),
                "graph": h(GRAPH),
            },
            {
                "method": "persistence",
                "choice": None,
                "model": model[S],
                "graph": h(GRAPH),
            },
        ],
    }
    return seal(
        {
            "manifest": manifest,
            "tasks": {"instrument": item},
            "protocol": identity.FORMAT,
            "rules": identity.rules(),
            "files": [],
            "runtime": identity.runtime([]),
            "models": sha256(archive.read_bytes()).hexdigest(),
        }
    )


def put(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True))
    return record[S]


def synthetic(root, fail=False):
    training, rows = make_inputs(root)
    method = make_method(root, training)
    item = method["tasks"]["instrument"]
    requests, truth, forecasts = [], [], []
    for i, row in enumerate(rows):
        x = audit.train.request(row)
        slot = h([TAG, i, x])
        requests.append({"slot": slot, "schedule": x})
        truth.append(
            {"slot": slot, "event": row["trajectory_id"], "targets": row["targets"]}
        )
        numeric = {
            "time": x["time"],
            "inputs": {U: row["inputs"]["pulse"]},
            "auxiliaries": {A: row["auxiliaries"]["side"]},
            "initial": {Y: 4.0, Z: 1.0},
            "covariates": {},
        }
        route = item["routes"][int(i == 1)]
        record = {
            "design": h(numeric),
            "fallback": i == 1,
            "model": route["model"],
            "review": GRAPH,
            "predicted": {
                Y: [4.0, 4.0, 4.0, 4.0],
                Z: [1.0 if i == 1 else 1.25, 1.0, 1.0, 1.0],
            },
        }
        forecasts.append(
            record
            | (
                {"method": "persistence", "failure": "unstable"}
                if i == 1
                else {"primary": "compact"}
            )
        )
    if fail:
        forecasts[-1] = {"design": forecasts[-1]["design"], "failed": "unstable"}
    public = seal({"split": "val", "method": method[S], "batch": {TAG: requests}})
    outcomes = seal({"request": public[S], "answers": {TAG: truth}})
    issued = seal(
        {"method": method[S], "request": public[S], "predictions": {TAG: forecasts}}
    )
    plan = h(
        {
            "split": "val",
            "method": method[S],
            "request": public[S],
            "predictions": issued[S],
            "outcomes": outcomes[S],
        }
    )
    report = score.task(item, rows, forecasts)
    receipts = {
        "instrument": put(
            root / "results" / TAG / "scores.json",
            seal({"plan": plan, "value": report}),
        )
    }
    summary = seal(
        {
            "split": "val",
            "plan": plan,
            "scores": receipts,
            **score.aggregate({"instrument": report}),
        }
    )
    return {
        "method": put(root / "method/method.json", method),
        "requests": put(root / "intake/public/requests.json", public),
        "outcomes": put(root / "intake/private/outcomes.json", outcomes),
        "predictions": put(root / "issued/predictions.json", issued),
        "summary": put(root / "results/summary.json", summary),
    }


def run(root, pins):
    return audit.audit(root, root / "training", root.parent / "check", pins)


def test_complete_receipt_duplicate_schedules_and_restart(tmp_path):
    root = tmp_path / "run"
    pins = synthetic(root)
    result = run(root, pins)
    assert run(root, pins) == result
    q = result["qualifications"]
    assert (
        q["pairs"]
        == q["pairs_with_changed_auxiliaries"]
        == q["pairs_switching_model"]
        == 2
    )
    assert q["measured"] == 3 and q["other_gaps_gt_1e-8"] == 2
    assert result["summary"]["event_summary"]["events"] == 3
    assert result["summary"]["fallbacks"] == 1
    # Variance 2/3 on both outputs. The three two-output means are 3/4, 11/4, 3/4.
    assert result["summary"]["mean"] == pytest.approx(17 / 12)
    (tmp_path / "check" / (TAG + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="artifact digest"):
        run(root, pins)


@pytest.mark.parametrize(
    "failure", ["domain", "fallback", "start", "truncated", "digest"]
)
def test_forecast_rejected_before_private_key(tmp_path, failure):
    root = tmp_path / "run"
    pins = synthetic(root)
    path = root / "issued/predictions.json"
    obj = json.loads(path.read_text())
    obj.pop(S)
    rows = obj["predictions"][TAG]
    if failure == "fallback":
        rows[1]["fallback"] = False
    elif failure == "start":
        rows[0]["predicted"][Y][0] += 1.0
    elif failure == "domain":
        rows[0]["predicted"][Z][-1] = 0.0
    elif failure == "truncated":
        rows.pop()
    if failure == "digest":
        pins["predictions"] = "0" * 64
    else:
        pins["predictions"] = put(path, seal(obj))
    (root / "intake/private/outcomes.json").unlink()
    with pytest.raises(
        ValueError,
        match=r"domain|fallback|measured start|Incomplete predictions|Commitment",
    ):
        run(root, pins)


def test_private_roster_wrong_start_and_changed_task_digest(tmp_path):
    root = tmp_path / "run"
    pins = synthetic(root)
    x = json.loads((root / "intake/public/requests.json").read_text())["batch"][TAG]
    key = json.loads((root / "intake/private/outcomes.json").read_text())["answers"][
        TAG
    ]
    a = deepcopy(key)
    a[0]["targets"]["wave"][0] += 1.0
    with pytest.raises(ValueError, match="observation at start"):
        audit._restore(x, a)
    with pytest.raises(ValueError, match="event roster"):
        audit._restore(x, list(reversed(key)))
    path = root / "results/summary.json"
    s = json.loads(path.read_text())
    s.pop(S)
    task = root / "results" / TAG / "scores.json"
    changed = json.loads(task.read_text())
    changed.pop(S)
    changed["value"]["events"][0]["rmse"]["wave"] = 0.5
    s["scores"]["instrument"] = put(task, seal(changed))
    pins["summary"] = put(path, seal(s))
    with pytest.raises(ValueError, match="Task score"):
        run(root, pins)


def test_whole_batch_failure_withholds_mean(tmp_path):
    root = tmp_path / "run"
    result = run(root, synthetic(root, fail=True))["summary"]
    assert result["mean"] is None and result["panel_mean"] is None
    assert result["event_summary"]["scored"] == 2
    assert result["event_summary"]["failed"] == 1
    assert result["sources"] == {"persistence": 1, "revision": 1, "failed": 1}


def test_custodian_mapping_and_fresh_seal(tmp_path):
    root = tmp_path / "run"
    pins = synthetic(root)
    public = tmp_path / "public"
    folder = public / "instrument"
    folder.mkdir(parents=True)
    for filename in ("train.json", "proposer_prompt.txt"):
        (folder / filename).write_bytes(
            (root / "training" / "instrument" / filename).read_bytes()
        )
    _, rows = make_inputs(tmp_path / "example")
    for r in rows:
        r["external_inputs"] = r.pop("inputs")
        r["fixed_covariates"] = r.pop("covariates")
    value = {"name": "val", "rows": rows}

    def write():
        body = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        (folder / "val.json").write_text(
            json.dumps({"value": value, "sha256": sha256(body).hexdigest()})
        )

    write()
    args = root, root / "training", tmp_path / "check", pins, public
    assert audit.audit(*args)["verified_sources"] == 1
    rows[-1]["targets"]["wave"][-1] += 0.1
    write()
    with pytest.raises(ValueError, match="Custodian mapping"):
        audit.audit(*args)


def test_missing_events_and_constant_variance_withhold_scores():
    assert audit._scale([0.1] * 40) == 0
    assert audit._errors([1, 2, 4], [7, 1, 3], 0) == (1.0, None)
    assert audit._summary(
        [{"nmse": 0.0, "status": "forecast"}, {"nmse": None, "status": "failed"}]
    ) == {
        "mean": None,
        "worst": None,
        "median": None,
        "scored": 1,
        "events": 2,
        "failed": 1,
    }
