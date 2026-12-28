"""Test fixed observation maps without retraining or renaming hidden states."""

from __future__ import annotations

import numpy as np

from scripts.feedback_paths import integrate

from . import channels, comparisons, monotone


def assignment(entry: dict, links: list[dict], available: set[str]) -> dict:
    """Require one coordinate to witness every linked role of a given sensor.

    Matching uses only the independent statements and frozen findings. In
    particular, a small measurement error cannot create a formal participant.
    """
    rows = []
    common = set(available)
    for link in links:
        lines = [
            f
            for f in entry["findings"]
            if f["claim"].get("citation") == link["citation"]
            and all(f["claim"].get(k) == v for k, v in link["claim"].items())
        ]
        if len(lines) != 1:
            raise ValueError("Broken claim link")
        f = lines[0]
        actors = sorted(set(f["participants"]) & available)
        if actors and (
            f["claim"]["status"] != "consistent" or f["claim"]["role"] != "required"
        ):
            raise ValueError("A missing finding cannot identify a participant")
        common.intersection_update(actors)
        rows.append(
            {"binding": link, "status": f["claim"]["status"], "eligible": actors}
        )
    if not links:
        return {"status": "unlinked", "eligible": [], "roles": []}
    status = (
        "no_common_hidden_witness"
        if not common
        else "multiple"
        if len(common) > 1
        else "unique"
    )
    return {"status": status, "eligible": sorted(common), "roles": rows}


def references(panel: channels.Panel) -> dict:
    """Report the best contemporaneous scalar proxy separately from rollouts."""
    d = panel.events
    reports = {}
    for name, y in panel.observations.items():
        reports[name] = {
            "constant": d.compare(y, {"constant": np.ones_like(y)}),
            "supplied": d.compare(
                y, {k: x for k, x in panel.reference.items() if k.startswith("u")}
            ),
            "observed": d.compare(y, panel.reference),
            "variance": d.variance(y),
            "links": panel.matches[name],
        }
    return reports


def inspect(
    panel: channels.Panel,
    name: str,
    signals: dict[str, np.ndarray],
    link: dict,
    response: monotone.Response,
) -> dict:
    """Report every coordinate, including the best attainable monotone error."""
    d = panel.events
    y = panel.observations[name]
    available = {k: signals[k] for k in link["eligible"]}
    all_scores = d.compare(y, signals)
    positive = d.compare(y, signals, origin=True)
    same = available.keys() == signals.keys()
    return {
        "all": all_scores,
        "positive": positive,
        "role": all_scores if same else d.compare(y, available),
        "role_positive": positive if same else d.compare(y, available, origin=True),
        "monotone": {k: response.bound(x) for k, x in signals.items()},
    }


def numerical_change(base: dict, fine: dict) -> dict:
    """Compare the two numerical realizations without using them for selection."""
    check = {}
    for k in ("all", "positive", "role", "role_positive"):
        a, b = base[k], fine[k]
        if a["status"] == b["status"] == "estimated":
            check[k] = {
                "score_change": b["nmse"] - a["nmse"],
                "switched_groups": sum(
                    p["selected"] != q["selected"]
                    for p, q in zip(a["folds"], b["folds"], strict=True)
                ),
            }
        else:
            check[k] = {"base": a["status"], "fine": b["status"]}
    check["monotone_lower_change"] = {
        k: fine["monotone"][k]["lower"] - v["lower"]
        for k, v in base["monotone"].items()
        if "lower" in v
    }
    return check


def resolution(t, entry: dict, panel: channels.Panel, parts: int, curves: dict) -> dict:
    """Fixed parameters, no model revision, no post-start target resets."""
    try:
        trace = channels.trace(t, entry["fit"], parts)
    except (ArithmeticError, RuntimeError) as e:
        return {
            "status": "numerical_failure",
            "reason": type(e).__name__,
            "parts": parts,
        }
    sensors = {}
    pairs = comparisons.design(t.brief, t.rows)
    for name, link in panel.matches.items():
        binding = assignment(entry, link, set(trace))
        role = {k: trace[k] for k in binding["eligible"]}
        y = panel.observations[name]
        changes = comparisons.contrast(panel.events, y, trace, pairs)
        sensors[name] = {
            "contrast": changes,
            "role_contrast": changes
            if role.keys() == trace.keys()
            else comparisons.contrast(panel.events, y, role, pairs),
            "assignment": binding,
            **inspect(panel, name, trace, binding, curves[name]),
        }
    return {
        "parts": parts,
        "status": "ready",
        "sensors": sensors,
        "coordinates": {k: x.tolist() for k, x in trace.items()},
    }


def evaluate(t, model: dict, panel: channels.Panel, curves: dict) -> dict:
    """A second resolution checks sensitivity. It cannot overwrite the first."""
    base = resolution(t, model, panel, integrate.FINE, curves)
    fine = resolution(t, model, panel, 2 * integrate.FINE, curves)
    change = None
    if base["status"] == fine["status"] == "ready":
        change = {
            k: numerical_change(v, fine["sensors"][k])
            for k, v in base["sensors"].items()
        }
    return {
        "primary": base,
        "refined": fine,
        "sensitivity": change,
        "identity": "unestablished",
    }
