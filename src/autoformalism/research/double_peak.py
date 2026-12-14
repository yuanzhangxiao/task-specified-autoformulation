"""A causal, training-only T2 insulin shape challenge for a frozen parent."""

from __future__ import annotations

import ast
from copy import deepcopy
from math import log

import numpy as np
from scipy.signal import find_peaks

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import discovery_checks as checks
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.meal_revision_metrics import MEAL
from autoformalism.research.multifeature_refit import Meal
from autoformalism.staged_topology import content_hash

FAMILIES = ("control", "interaction", "glucose", "meal2", "meal3")
# A numerical feature detector, deliberately below the prior 1 pmol/L screen
# for the main peak. Report absolute magnitudes and sensitivity separately.
MIN_DROP = 0.1
MIN_GAP = 4


def pair(values: np.ndarray, floor: float = MIN_DROP) -> dict | None:
    """Locate the strongest distinct earlier peak preceding the global maximum."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) < 3 or not np.isfinite(y).all() or floor <= 0:
        raise ValueError("Expected a finite response and positive floor")
    last = int(y.argmax())
    if last == 0 or last == len(y) - 1 or np.count_nonzero(y == y[last]) != 1:
        return None
    peaks = find_peaks(y, prominence=floor)[0]
    if last not in peaks:
        return None
    options = []
    for i in peaks[peaks < last]:
        j = int(i) + int(np.argmin(y[i:last]))
        fall = float(y[i] - y[j])
        if min(j - i, last - j) >= MIN_GAP and fall >= floor:
            options.append((fall, int(i), j))
    if not options:
        return None
    depth, first, trough = max(options)
    return {
        "minutes": [first, trough, last],
        "levels": y[[first, trough, last]].tolist(),
        "dip": depth,
        "peaks_before_main": int(sum(peaks < last)),
    }


def compare(meal: Meal, prediction: np.ndarray) -> dict:
    """Detect peaks on the forecast clock and also score the measured intervals."""
    if prediction.shape != meal.time.shape or not np.allclose(np.diff(meal.time), 1):
        raise ValueError("Expected aligned minute samples")
    expected, actual = pair(meal.measured), pair(prediction)
    if not expected:
        raise ValueError("Missing observed reversal")
    i, j, k = expected["minutes"]
    errors = []
    if actual is None:
        errors.append("missing_pair")
    else:
        if actual["peaks_before_main"] != 1:
            errors.append("additional_peaks")
        if (
            max(
                abs(a - b)
                for a, b in zip(expected["minutes"], actual["minutes"], strict=True)
            )
            > 10
        ):
            errors.append("landmark_timing")
        if not 0.5 <= actual["dip"] / expected["dip"] <= 2:
            errors.append("dip_size")
    if not prediction[i] > prediction[j] < prediction[k]:
        errors.append("direction")
    return {
        "observed": expected,
        "predicted": actual,
        "on_observed_clock": prediction[[i, j, k]].tolist(),
        "issues": errors,
    }


def landmarks(meals: list[Meal], channel: np.ndarray) -> np.ndarray:
    """Fit levels, change magnitudes and local tangent errors at both peaks.

    Linear in the residuals so the same operator applies to rollout tangents.
    Normalize to the response range with a floor on small dip weights.
    """
    from collections import Counter

    groups = Counter(m.group for m in meals)
    blocks = []
    for meal in meals:
        event = pair(meal.measured)
        if not event:
            raise ValueError("Expected measured two-peak meal")
        i, j, k = event["minutes"]
        ix = np.array([i, j, k])
        r = channel[meal.section]
        if i < 3 or k + 3 >= len(r):
            raise ValueError("Missing local slopes")
        amp = np.ptp(meal.measured)
        scale = 100 / (amp * np.sqrt(groups[meal.group]))
        # Match the dip, without requiring an all-but-flat trace to be exact.
        weight = min(40, 0.5 * amp / event["dip"])
        blocks.extend(
            [
                scale * r[1:] / np.sqrt(len(r) - 1),
                scale * r[ix] / np.sqrt(3),
                3 * scale * (r[ix + 3] - r[ix - 3]),
                weight * scale * (r[[i]] - r[[j]]),
                2 * scale * (r[10:] - r[:-10]) / np.sqrt(len(r) - 10),
            ]
        )
    return np.vstack(blocks) / np.sqrt(len(groups))


def edit(case: tuple, family: str) -> tuple:
    """Propose nested responses without changing the external insulin pathway."""
    if family not in FAMILIES:
        raise ValueError("Unknown response family")
    (contract, item, rows), prior = case
    if prior["fit_ids"] != [r["trajectory_id"] for r in rows] or not all(
        k.startswith("train_") for k in prior["fit_ids"]
    ):
        raise ValueError("Expected the original training panel")
    child = deepcopy(item)
    spec = child["spec"]
    graph, f = spec["graph"], spec["formula"]
    original = prior["fit"]
    if (
        original["graph_sha256"] != content_hash(graph)
        or original["formula_sha256"] != content_hash(f)
        or item["target"] != "I"
        or not {"Gt", "Gp", "autoM0"} <= set(graph["sources"]["I"])
        or MEAL not in contract["external_inputs"]
    ):
        raise ValueError("Different parent")
    if family == "control":
        return case
    eq = f["equations"]
    parser = RestrictedParser()
    tree = parser.parse(eq["I"], location="I").tree
    (floor,) = [
        x for x in ast.walk(tree) if isinstance(x, ast.Call) and x.func.id == "max"
    ]
    if not isinstance(floor.args[0], ast.Constant) or floor.args[0].value != 0:
        raise ValueError("Unknown insulin target")
    # Common scaling based solely on the public training panel.
    gp, gt = [
        float(np.median([r[d][name][0] for r in rows]))
        for name, d in (("Gp", "targets"), ("Gt", "auxiliaries"))
    ]
    p = f"((Gp-{gp})/100)"
    x = f"((Gt-{gt})/50)"
    positive = f"max(0,{p})"
    params = {}
    additions = []
    names = (
        set(graph["variable_types"])
        | set(f["parameters"])
        | set(contract["external_inputs"])
        | set(contract["auxiliaries"])
    )

    def memory(key, source, signal, rate, tau):
        if {key, rate} & names:
            raise ValueError("Memory name collision")
        params[rate] = -log(tau)
        graph["variable_types"][key] = "differential"
        graph["initializers"][key] = {
            "mode": "map",
            "public_initials": [],
            "state_initials": [],
        }
        graph["sources"][key] = sorted([key, source])
        f["initializers"][key] = "0"
        eq[key] = f"exp({rate})*(({signal})-{key})"
        spec["evidence"]["memory_drivers"][key] = source

    if family == "interaction":
        terms = [
            f"{p}*{x}",
            f"{p}*autoM0",
            f"{x}*autoM0",
            f"{p}**2",
            f"{x}**2",
            "autoM0**2",
        ]
    else:
        if family == "glucose":
            memory("fastPool", "Gp", positive, "fastRate", 7.0)
            fast = f"max(0,{p}-fastPool)"
        else:
            source, signal = MEAL, f"{MEAL}/5"
            for j in range(int(family[-1])):
                key = f"mealPool{j}"
                memory(key, source, signal, "fastRate", 8.0)
                source = signal = key
            fast = signal
        memory("slowPool", "Gp", positive, "slowRate", 22.0)
        terms = [fast, f"{fast}*{positive}", "slowPool", "slowPool**2"]
    for j, term in enumerate(terms):
        key = f"shapeGain{j}"
        if key in names:
            raise ValueError("Gain name collision")
        params[key] = 0.0
        additions.append(f"{key}*({term})")
    new = parser.parse("100*(" + "+".join(additions) + ")", location="edit")
    floor.args[1] = ast.BinOp(floor.args[1], ast.Add(), new.tree.body)
    eq["I"] = ast.unparse(tree)
    f["parameters"].update(params)
    graph["sources"]["I"] = sorted(
        parser.parse(eq["I"], location="I").symbols - f["parameters"].keys()
    )
    spec["family"] += "-double-peak-" + family
    spec["response_extension"] = {"terms": terms, "family": family}
    child["preflight"] = checks.preflight(contract, spec, rows)
    child["support"] = analyze_support(contract, spec, rows)
    if child["preflight"]["reasons"] or child["support"] != item["support"]:
        raise ValueError("Changed eligibility")
    fit = original | {
        "parameters": original["parameters"] | params,
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(f),
    }
    return (contract, child, rows), prior | {"fit": fit}
