"""Evidence and constraints for a single localized terminal-equation edit."""

from __future__ import annotations

from math import isclose, isfinite

import numpy as np

from autoformalism.research.readout_discovery import LAG
from autoformalism.research.readout_terms import compile_terms

MODES = ("original", "hard", "protected")
TOLERANCE = 2e-8
SLOTS = ("one", "two", "three")


def _terms(key: str) -> list[str]:
    return [
        "*".join("H" if s == LAG else s for s in t.split("*")) for t in key.split("+")
    ]


def bind(parent: dict, signals: list[str]) -> dict:
    """Locate one replaceable signal from the previous transfer study."""
    base = parent["common"]
    loss = max(r["per_target"]["U"] for r in base["starts"].values())
    folds = parent["stability"]
    if not loss > 0 or not folds or not all(r["key"] for r in folds):
        raise ValueError("Missing removal baseline or omission results")
    support = {}
    fixed, free = [], []
    for raw in base["key"].split("+"):
        (term,) = _terms(raw)
        removed = base["exclusions"][raw]["nmse"]
        if len(removed) != 2 or not all(isfinite(x) and x >= 0 for x in removed):
            raise ValueError("Missing removal evidence")
        fraction = sum(term in _terms(r["key"]) for r in folds) / len(folds)
        ratio = max(removed) / loss
        lagged = "H" in term.split("*")
        locked = lagged and "*" in term and ratio >= 1.05 and fraction >= 0.75
        support[term] = {
            "without_over_reference": ratio,
            "omission_frequency": fraction,
            "protected": locked,
        }
        (fixed if lagged else free).append(term)
    if (
        not any(t["protected"] for t in support.values())
        or len(free) != 1
        or free[0] not in signals
    ):
        raise ValueError("No supported single-signal edit")
    return {"support": support, "fixed": fixed, "editable": free[0], "signals": signals}


def doses(rows: list[dict]) -> dict[str, float]:
    """Integrate training-only public meal rates on their original knots."""
    out = {}
    for r in rows:
        name = r["trajectory_id"]
        t = np.asarray(r["time"], dtype=float)
        rate = np.asarray(r["inputs"]["meal_rate_g_per_min"], dtype=float)
        if (
            not name.startswith("train_")
            or name in out
            or t.ndim != 1
            or len(t) < 2
            or rate.shape != t.shape
            or not np.all(np.diff(t) > 0)
            or not np.isfinite([t, rate]).all()
            or rate.min() < 0
        ):
            raise ValueError("Invalid training event")
        out[name] = float(np.diff(t) @ ((rate[:-1] + rate[1:]) / 2))
    return out


def limits(reference: dict, amounts: dict[str, float]) -> dict:
    """Protect the largest forcing and worst reference prediction, including ties."""
    losses = {k: r["U"] for k, r in reference["event_targets"].items()}
    if (
        not losses
        or losses.keys() != amounts.keys()
        or not all(
            isfinite(x) and x >= 0 for x in (*losses.values(), *amounts.values())
        )
    ):
        raise ValueError("Different training loss roster or invalid values")
    hard = sorted(
        k
        for k in losses
        if isclose(losses[k], max(losses.values()))
        or isclose(amounts[k], max(amounts.values()))
    )
    return {
        "nmse": losses,
        "hard": hard,
        "caps": {k: v if k in hard else v * 1.1 for k, v in losses.items()},
    }


def tighten(
    ids: list[str], original: np.ndarray, budget: dict, mode: str
) -> np.ndarray:
    """Intersect the disposal cap with the residual budget for all targets."""
    if (
        mode not in MODES
        or len(set(ids)) != len(ids)
        or set(ids) != budget["caps"].keys()
    ):
        raise ValueError("Different event labels or unknown constraint mode")
    if (
        original.shape != (len(ids),)
        or not np.isfinite(original).all()
        or original.min() < 0
    ):
        raise ValueError("Invalid original budgets")
    cap = original.copy().astype(float)
    for j, k in enumerate(ids):
        if mode == "protected" or (mode == "hard" and k in budget["hard"]):
            cap[j] = min(cap[j], budget["caps"][k])
    return cap


def alternatives(binding: dict) -> dict[str, str]:
    """Apply three prespecified curvature operations to the editable factor."""
    y = binding["editable"]
    return {"one": f"{y}**2*{y}", "two": f"{y}**2/(1+{y})", "three": f"{y}*log(1+{y})"}


def register(binding: dict, reply: dict | None) -> tuple[dict, dict]:
    """Compose the new column with locked interactions, sharing canonical duplicates."""
    fixed, var = binding["fixed"], binding["editable"]
    names = tuple(binding["signals"])
    reference = [*fixed, var]
    proposals = {"square": [*fixed, f"{var}**2"]}

    def canonical(terms):
        return tuple(atom.key for atom in compile_terms(terms, names))

    controls = {canonical(reference), canonical(proposals["square"])}
    locked = set(canonical(fixed))
    registered = {}
    ledger = {}
    for arm, options in (("deterministic", alternatives(binding)), ("gpt_oss", reply)):
        slots = ledger[arm] = []
        seen = set()
        for field in SLOTS:
            if options is None:
                slots.append({"status": "missing_response"})
                continue
            terms = [*fixed, options[field]]
            try:
                atoms = compile_terms(terms, names)
                key = tuple(a.key for a in atoms)
                (edit,) = (a for a in atoms if a.key not in locked)
                if var not in edit.symbols:
                    raise ValueError("Lost editable signal")
            except ValueError as exc:
                slots.append({"status": "invalid", "reason": str(exc)})
                continue
            if key in controls or key in seen:
                slots.append({"status": "control" if key in controls else "duplicate"})
                continue
            seen.add(key)
            shared = key in registered
            if not shared:
                registered[key] = label = arm + "_" + field
                proposals[label] = terms
            slots.append(
                {"status": "accepted", "key": registered[key], "shared": shared}
            )
    return proposals, ledger
