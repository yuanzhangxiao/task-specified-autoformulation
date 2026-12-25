"""Join the independent evaluator key to locked decisions, after both commitments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import study

from . import metrics, systems

NAMES = ("none", "current_only", "history")
BINARY = ("effect", "history", "material", "material_history")


def _over(value, delta) -> bool | None:
    return None if value is None else bool(value > delta)


def _interval(s: dict | None, value: float | None) -> dict:
    if s is None and value is None:
        return {"lower": None, "upper": None, "covered": None, "evidence": None}
    if s is None or value is None:
        raise ValueError("Assessment and noiseless comparison differ")
    lo, hi = s["lower"], s["upper"]
    return {
        "lower": lo,
        "upper": hi,
        "covered": lo <= value and (hi is None or value <= hi),
        "evidence": s["evidence"],
    }


def _triple(out: dict, name: str, weights, j: int):
    """Only display and score previous graph weights on their original domain."""
    loss = top = wrong = None
    if weights is not None:
        loss = metrics.brier(weights, j)
        p = np.asarray(weights, dtype=float)
        weights = (p / p.sum()).tolist()
        top = max(weights) >= 0.95
        wrong = bool(top and int(p.argmax()) != j)
    out["brier_" + name], out["top_" + name], out["wrong_" + name] = loss, top, wrong
    if name in ("previous", "historical", "spherical", "with_training"):
        out[name + "_effect"] = None if weights is None else sum(weights[1:])


def record(identifier: str, d: dict, t: dict) -> dict:
    """One row per simulated system, regardless of how many statements use it."""
    j = systems.CLASSES.index(t["class"])
    nx, x = t["x"]
    nz, z = t["z"]
    delta = d["sizes"]["threshold"]
    if (
        d["dimensions"] != [nx, nz]
        or d["prior"]["delta"] != delta
        or delta != 0.5 * t["sd"]
        or d["prior"]["scale"] != t["sd"]
        or d["used_for_exclusion"]
        or d["prior"]["masses"] != [1 / 3] * 3
    ):
        raise ValueError("Mismatched design or score")
    depth = d["protected_ranks"]["depth"]
    if depth not in range(3) or d["survive"] != list(systems.CLASSES[depth:]):
        raise ValueError("Mismatched protected decision")
    size = max((v for v in (x, z) if v is not None), default=None)
    q = d["probability"]
    old = d["comparison_only"]
    out = {
        "id": identifier,
        "family": t["family"],
        "regime": t["regime"],
        "block": t["block"],
        "class": t["class"],
        "depth": depth,
        "wrong_exclusion": j < depth,
        "survive": "".join(d["survive"]),
        "flags": "|".join(d["flags"]),
        "old_available": not old["withheld"],
        "x_count": nx,
        "z_count": nz,
        "both": bool(nx and nz),
        "sd": t["sd"],
        "threshold": delta,
        "x_size": x,
        "z_size": z,
        "size": size,
        "true_effect": j > 0,
        "true_history": j == 2,
        "true_material": _over(size, delta),
        "true_material_history": _over(z, delta),
    }
    for key in ("none", "current_only", *BINARY):
        out["p_" + key] = q["central"][key]
        for bound in ("low", "high"):
            out[bound + "_" + key] = q.get("sensitivity", {}).get(bound, {}).get(key)
    for key in ("central", "spherical", "with_training"):
        weights = [q.get(key, {}).get(k) for k in NAMES]
        _triple(out, key, weights if nx and nz and None not in weights else None, j)
    _triple(out, "previous", old["previous"] if not old["withheld"] else None, j)
    _triple(out, "uniform", [1 / 3] * 3 if nx and nz else None, j)
    _triple(out, "historical", metrics.HISTORICAL[depth] if nx and nz else None, j)
    joint = []
    for prefix, k, v in (
        ("x", "different_current", x),
        ("z", "same_current_different_history", z),
        ("max", "largest_observed_block", size),
    ):
        s = d["sizes"][k]
        bounds = _interval(s, v)
        out.update({prefix + "_" + name: a for name, a in bounds.items()})
        if prefix != "max":
            out[prefix + "_power"] = s["power_at_delta"] if s else None
            if s:
                joint.append(bounds["covered"])
    out["joint_covered"] = all(joint) if joint else None
    for key, ans in d["statements"].items():
        out["claim_" + key] = ans["judgement"]
    return out


def load(folder: Path, root: Path, receipt: str) -> list[dict]:
    """Refuse a changed decision, label, measurement or design after release."""
    ref = storage.read(folder / "label-receipt.json", receipt)
    ids.exact(ref, {"results", "bank", "outcomes", "protocol", "labels"})
    protocol = storage.read(folder / "protocol.json", ref["protocol"])
    labels = storage.read(folder / "labels.json", ref["labels"])
    responses = storage.read(folder / "b.json", ref["outcomes"])
    public = study.manifest(folder, protocol["manifest"])
    if (
        content_hash(labels) != protocol["labels"]
        or content_hash(responses) != protocol["measurements"]
        or len(labels) != protocol["n"]
        or ids.sha(root / "bank.json") != ref["bank"]
    ):
        raise ValueError("Provenance differs")
    index = storage.read(root / "results.json", ref["results"])
    linked = ids.read(root / "release.json", index["plan"])
    if any(ref[k] != linked[k] for k in ("outcomes", "bank")):
        raise ValueError("Measurement or bank differs")
    d = study.decisions(root, ref["results"])
    for x in (d, public, responses):
        ids.exact(x, set(labels))
    return [record(i, d[i], labels[i]) for i in sorted(labels)]
