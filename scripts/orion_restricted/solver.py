"""Paired continuation on coefficients absent from the entire resting response."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_continuation import change
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_grouped import cold
from scripts.orion_grouped.panel import _record, _stage
from scripts.orion_reentry import clock, model, review
from scripts.orion_selection.phase import _oriented

from . import invariance

POLICY = {
    "version": "unforced-invariance-1",
    "parent": review.POLICY,
    "preserve": "all states at zero command from initialization",
}


def identity():
    return {
        "estimator": model.identity(),
        "local": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(invariance.__file__),
                Path(__file__).with_name("__init__.py"),
            )
        },
    }


class Restricted(review.Compare):
    """Use fewer coordinates in optimization only. Keep full nuisance checks."""

    def solve(self, point, mask, arm, zero):
        indexes = mask["free"]
        if arm == "refit":
            indexes = indexes[:-1]
        if arm == "original":
            indexes = []
        if set(indexes) - {*self.free, len(point) - 1}:
            raise ValueError("A fixed initial contrast cannot be released")
        opt = {"point": point.tolist(), "evaluations": 0}
        result = {}
        if indexes:
            try:
                opt = review.optimize(self.sim, point, indexes)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                return {"failure": str(exc), "optimizer": opt}
        p = opt["point"]
        result["optimizer"] = opt
        result["released"] = invariance.check_mask(mask, point, p, arm)
        try:
            check = (
                zero
                if arm == "original"
                else invariance.replay(self.data, self.family, p)
            )
            if check != zero:
                raise RuntimeError("Changed resting response during refit")
            result["resting"] = check
            result["stress"] = self.assess(p)
            result["audit"] = self.certify(p)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            result["failure"] = str(exc)
        return result


def compare(text, rows, prior, checkpoint, create):
    root = Path(checkpoint)
    code = identity()
    scope, _ = cold.scope(text, rows)
    config = {
        "policy": POLICY,
        "public": content_hash([text, rows]),
        "prior": prior[0] if prior else None,
    }
    pin = (locks.pin if create else cold.check_plan)(root, config, code)

    def finish(**payload):
        if identity() != code:
            raise ValueError("Changing numerical policy")
        return _record(
            root / "decision.json",
            {
                "plan": pin,
                "training_only": True,
                "scientific_assessment": "unresolved",
                **payload,
            },
            create,
        )

    if "excluded" in scope:
        return finish(abstain=scope["excluded"])
    src, tgt, scales, raw = prepare(rows)
    if scales["input_origin"] != 0.0:
        return finish(abstain="Zero command changes during input centering")
    receipts, family, parent = model._parents(root, rows, scope["mode"], prior, create)
    if parent is None:
        return finish(abstain="No qualified parent", receipts=receipts)
    change.verify(parent, family)
    data, signs = _oriented(raw)
    evidence = start_evidence(data)
    if (src, tgt, scales, signs, evidence) != (
        parent["input"],
        parent["target"],
        parent["scales"],
        parent["orientation"],
        parent["structure"]["contrast"],
    ):
        raise ValueError("Incompatible training preparation")
    mask = invariance.design(family, scales)
    point = np.asarray(
        [parent["parameters"][k] for k in clock.LOOPS[family].NAMES] + [0.0]
    )
    zero = invariance.replay(data, family, point)
    trials = {}
    seals = {}
    judge = None
    for arm in review.ARMS[:3]:

        def compute(key=arm):
            nonlocal judge
            if judge is None:
                judge = Restricted(data, family, evidence["decay"])
            return judge.solve(point, mask, key, zero)

        key = content_hash([pin, receipts, mask, arm, zero])
        record = _stage(root, arm, key, compute, create)
        seals[arm] = sealed_read(root / (arm + ".json"))["artifact_sha256"]
        p = record["optimizer"]["point"]
        released = invariance.check_mask(mask, point, p, arm)
        if "failure" not in record and (
            released != record["released"] or record["resting"] != zero
        ):
            raise ValueError("Missing or inconsistent rest certificate")
        trials[arm] = record
    common = {
        "mask": mask,
        "receipts": receipts,
        "family": family,
        "trials": trials,
        "seals": seals,
    }
    if "failure" in trials["original"]:
        return finish(abstain="Original failed replay", **common)
    if abs(trials["original"]["audit"]["nmse"] - parent["training_nmse"]) > 1e-8:
        raise ValueError("Different original performance")
    exports = {
        arm: model._export(parent, family, trial, arm)
        for arm, trial in trials.items()
        if "failure" not in trial
    }
    return finish(**common, models=exports, **review.select(trials))


def fit(text: str, rows: list[dict], *, checkpoint: Path, prior=None) -> dict:
    """Run one matched study on the current fitting subset, or resume it."""
    with _lock(Path(checkpoint)):
        return compare(text, rows, prior, checkpoint, True)


def verify(text: str, rows: list[dict], *, checkpoint: Path, prior=None) -> dict:
    """Read all prior optimizer receipts and rederive the training-only decision."""
    return compare(text, rows, prior, checkpoint, False)
