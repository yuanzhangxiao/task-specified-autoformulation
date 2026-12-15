"""Fit, revise and freeze grouped forecasts before any transfer comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from autoformalism.research import lifespan_repair as lr
from autoformalism.staged_topology import content_hash
from scripts import fit_public_age_proposals as trial
from scripts import prepare_lifespan_proposals as study
from scripts import refit_incidence_profiles as ref

CONTROL = "rate-z-2_1"


def _identity(data, source):
    files = [
        __file__,
        lr.__file__,
        study.__file__,
        ref.__file__,
        trial.__file__,
        ref.ode.__file__,
        ref.gr.__file__,
        ref.engine.__file__,
        ref.inc.__file__,
        ref.notation.__file__,
        ref.revision.__file__,
        ref.study.__file__,
    ]
    return {
        "answers": content_hash(source),
        "table": content_hash([data.cases.tolist(), data.exposure.tolist()]),
        "code": {
            Path(n).name: hashlib.sha256(Path(n).read_bytes()).hexdigest()
            for n in files
        },
        "versions": {k: version(k) for k in ["casadi", "scipy", "numpy"]},
    }


def proposals(table: Path, batch: Path):
    """Refuse stale or partially downloaded requests."""
    if not (batch / "design.json").exists():
        raise ValueError("Missing public design")
    study.prepare(table, batch)
    audit = study.api.audit(batch)
    if any(r["status"] in {"reserved", "pending"} for r in audit.values()):
        raise ValueError("Incomplete 20B batch")
    replies = study.api.responses(batch)
    return {key: replies.get(key) for key in audit}, audit


def _fit(direction, data, w, pair):
    fit = ref.generated(data, w, direction, pair)
    gains = fit["estimate"]["gains"]
    params = fit["estimate"]["params"] | {"gain": gains[0]}
    if len(gains) == 2:
        params["floor_gain"] = gains[1]
    z = lr.menu(len(gains) == 2)[0].apply(direction["spec"])
    pred = lr.replay(z, params, w.stop)
    return {
        "spec": direction["spec"],
        "params": params,
        "status": "fit",
        "baseline": lr.features(data, pred["predicted"]) | pred,
    }


def _initial(reply, data, w, control):
    try:
        spec = ref.ode.specification(ref.notation.clean(reply))
        direction = {"spec": spec, "term": "none"}
        if control:
            direction = ref.revision._directions(spec)[CONTROL]
    except trial.FAILURES as exc:
        return {"status": "invalid", "reason": str(exc)[:180]}
    try:
        return _fit(direction, data, w, ref.gr.factors(spec) if control else [])
    except trial.FAILURES as exc:
        return {"status": "fit_failed", "reason": str(exc)[:180]}


def _reference(raw, w):
    """Reproduce the comparison model only after the control decision."""
    c = next(c for c in ref.inc.candidates() if c.name == "linear-power")
    fit = ref.reference(raw, w, c)["estimate"]
    model = c.compile(80)
    row = SimpleNamespace(
        time=np.arange(5 * w.stop + 1, dtype=float),
        targets={},
        inputs={},
        covariates={},
        auxiliaries={},
    )
    x = np.array([fit["params"][n] for n in model.parameters])
    annual = ref.inc._rates(model, model.record(row), x) * 5 * fit["gains"][0]
    return lr.features(raw, lr.pool(annual.reshape(-1, 5).mean(axis=1))) | {
        "split": [float(annual[0]), float(annual[1:5].mean())],
        "estimate": fit,
    }


def _edit(initial, data, w, edit):
    try:
        return lr.search(
            initial["spec"], initial["params"], data, w.stop, initial["baseline"], edit
        )
    except trial.FAILURES as exc:
        return {"reason": str(exc)[:180]}


def optimize(folder, data, w, identity, initial):
    """Attempt coefficient-only recovery first, then the protected neighborhood."""
    records = {}
    baseline = initial["baseline"]
    for edit in lr.menu("floor_gain" in initial["params"]):
        if len(records) == 1:
            winner = lr.choose(records, baseline)
            if winner == "parent":
                break
            if winner:
                key, mode = winner.split("/")
                if records[key][mode]["maximum"] <= 10:
                    break
        records[edit.label] = trial._checkpoint(
            folder / f"{edit.label}.json",
            content_hash([identity, initial, edit.label]),
            lambda edit=edit: _edit(initial, data, w, edit),
        )
    decision = lr.choose(records, baseline)
    return {"choice": decision, "edits": records}


def experiment(table: Path, folder: Path, batch: Path, *, tail: int = 2, control=False):
    """A control uses the archived all-age leader, never a fresh proposal."""
    if tail not in [1, 2, 3]:
        raise ValueError("Need an open-group scenario")
    w = ref.Window(0, tail)
    data = ref.read_table(table)
    if control:
        answers = {CONTROL: study.api.responses(batch)["p08"]}
        audit = {}
    else:
        answers, audit = proposals(table, batch)
    policy = _identity(data, [answers, audit]) | {"control": control, "tail": tail}
    trial._save_once(folder / "policy.json", policy)
    key = content_hash(policy)
    fits = {}
    for label, reply in answers.items():
        if reply is None:
            fits[label] = audit[label]
        else:
            fits[label] = trial._checkpoint(
                folder / "parents" / f"{label}.json",
                content_hash([key, label]),
                lambda reply=reply: _initial(reply, data, w, control),
            )
    parents = {}
    for arm in ["control"] if control else study.prior.PLAN["arms"]:
        ok = [
            n
            for n, row in fits.items()
            if row["status"] == "fit" and (control or n.startswith(arm))
        ]
        parents[arm] = min(
            ok, key=lambda n: (fits[n]["baseline"]["deviance"], n), default=None
        )
    trial._save_once(folder / "parents.json", {"roster": fits, "selected": parents})
    return finalize(parents, fits, folder, data, w, key, control)


def finalize(parents, fits, folder, data, w, key, control):
    """Run the same protected search for all arms, then seal transfer predictions."""
    locks = {}
    decisions = {}
    for label in parents.values():
        if label is None:
            continue
        attempt = optimize(folder / label, data, w, key, fits[label])
        decision = attempt["choice"]
        decisions[label] = decision
        locks[label] = fits[label]["baseline"]
        if decision and decision != "parent":
            edit, mode = decision.split("/")
            locks[label + "-revision"] = attempt["edits"][edit][mode]
        trial._save_once(folder / label / "decision.json", attempt)
    trial._save_once(folder / "decisions.json", decisions)
    if control:
        locks["linear-power"] = trial._checkpoint(
            folder / "reference.json", key, lambda: _reference(data, w)
        )
    trial._save_once(folder / "locked.json", locks)
    for name, field in [("locked", "predicted"), ("split", "split")]:
        trial._save_once(
            folder / f"{name}-rates.json", {k: v[field] for k, v in locks.items()}
        )
    return {
        "parents": parents,
        "choices": decisions,
        "mape": {k: v["mape"] for k, v in locks.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("batch", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--control", action="store_true")
    p.add_argument("--tail", type=int, choices=[1, 2, 3], default=2)
    args = p.parse_args()
    print(
        json.dumps(
            experiment(
                args.table,
                args.folder,
                args.batch,
                tail=args.tail,
                control=args.control,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
