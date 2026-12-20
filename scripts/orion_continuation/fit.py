"""Short, independent same-graph refinements from authenticated cold fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice.selection import risk
from scripts.graph_release import locks
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_grouped import cold
from scripts.orion_nested import scratch
from scripts.orion_selection import phase

from . import change

CAP = 320
FRACTION = 0.95
POLICY = {
    "cap": CAP,
    "risk_ratio": FRACTION,
    "controls": ["original", "polish", "expanded"],
    "version": "inner-estimate-continuation-1",
    "protect": "certified training NMSE",
    "optimizer": "Same free full-event fine-grid least squares for all four starts.",
}


def identity() -> dict:
    return {
        "parent": cold.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(change.__file__),
                Path(__file__).with_name("__init__.py"),
            )
        },
    }


def select(parent: dict, trials: list[dict]) -> dict:
    """Compare the parent alone, one polish and the whole four-slot portfolio."""
    before = risk(parent)["risk"]
    errors = []
    for t in trials:
        if "model" not in t:
            errors.append("unavailable")
            continue
        score = risk(t["model"])["risk"]
        if not score < before or score > FRACTION * before:
            errors.append("risk_reduction")
        elif t["model"]["training_nmse"] > parent["training_nmse"]:
            errors.append("training_regression")
        else:
            errors.append(None)

    def best(n):
        return min(
            (i for i in range(n) if errors[i] is None),
            key=lambda i: (risk(trials[i]["model"])["risk"], i),
            default=None,
        )

    return {
        "rejections": errors,
        "slots": {"original": None, "polish": best(1), "expanded": best(len(trials))},
    }


def _trial(m, judge, source, family, slot, context):
    src, target, scales, signs, turns, evidence = context
    trial = {"slot": slot, "evaluations": 0}
    if "failure" in source:
        return trial | {"failure": source["failure"]}
    change.verify(source, family)
    trial["origin"] = source["artifact_sha256"]
    decay = evidence["decay"]
    free = [i for i in range(len(m.NAMES)) if i != 1 or decay is None]
    try:
        info = change.seed(family, source, scales, signs, decay)
        trial["transport"] = info
        result = m.search.refine(judge.sim, info["start"], free, CAP)
        trial["evaluations"] = result["evaluations"]
        trial["optimizer"] = result
        if result.get("rollout_loss") is None:
            return trial | {"failure": result.get("failure", "No finite rollout")}
        point = result["point"]
        assessment = judge.assess(point)
        trial["selection"] = assessment
        audit = judge.certify(point)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return trial | {"failure": str(exc)}
    history = {
        "slot": slot,
        "path": "same_graph",
        "limit": CAP,
        "selection": assessment,
        **result,
    }
    payload = {
        "routes": {"stable": slot},
        "history": [history],
        "audits": {slot: audit},
        "evaluations": trial["evaluations"],
    }
    model = m._export(payload, "stable", src, target, scales, signs, turns, evidence)
    change.verify(model, family)
    return trial | {"model": model}


def fit(
    rows: list[dict], family: str, parent: dict, starts: list[dict], *, checkpoint: Path
) -> dict:
    """Use a single fitting set, a qualified original, and its three inner fits."""
    if family not in scratch.FAMILIES or len(starts) != 3:
        raise ValueError("Expected one supported family and three inner fits")
    change.verify(parent, family)
    m = scratch.FAMILIES[family]
    src, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    evidence = start_evidence(data)
    turns = parent["structure"]["constant_command_turns"]
    if (
        scales != parent["scales"]
        or signs != parent["orientation"]
        or src != parent["input"]
        or target != parent["target"]
        or parent["structure"]["contrast"] != evidence
        or not cold.design.evidence(rows)
    ):
        raise ValueError("Inconsistent parent preparation")
    context = (src, target, scales, signs, turns, evidence)
    root = Path(checkpoint)
    schema = {
        "training": content_hash(rows),
        "family": family,
        "parent": content_hash(parent),
        "starts": content_hash(starts),
        "policy": POLICY,
    }
    with _lock(root):
        pin = locks.pin(root, schema, identity())
        judge = m.search.Judge(data)
        point = [parent["parameters"][k] for k in m.NAMES]
        if (
            judge.assess(point) != parent["optimizer"]["selection"]
            or judge.certify(point) != parent["audit"]
        ):
            raise ValueError("Unverified original risk or activity")
        trials = []
        receipts = []
        for i, source in enumerate([parent, *starts]):
            key = f"slot-{i}"
            token = content_hash([pin, key])

            def run(s=source, k=key):
                return _trial(m, judge, s, family, k, context)

            item = locks.stage(root, key, token, run)
            trials.append(item)
            receipts.append(sealed_read(root / (key + ".json"))["artifact_sha256"])
        decision = select(parent, trials)
        if cold.check_plan(root, schema, identity()) != pin:
            raise ValueError("Fitter changed")
        return sealed_write(
            root / "decision.json",
            {
                "plan": pin,
                "training": schema["training"],
                "family": family,
                "original": parent,
                "trials": trials,
                "receipts": receipts,
                "evaluations": sum(v["evaluations"] for v in trials),
                **decision,
            },
        )
