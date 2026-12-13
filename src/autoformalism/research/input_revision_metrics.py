"""Training diagnostics for an input revision with a matched schedule contrast.

The observed comparison includes the changed auxiliary histories. For the
conditional model contrast only the comparison event's input is replaced by
the reference schedule, with every other channel and fitted coefficient frozen.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.public_freeze_policy import _ancestors


def _peak(curve: dict, target: str) -> dict:
    """Time and value of the first absolute level maximum, including time zero."""
    values = {}
    for field in ("observed", "predicted"):
        y = curve[field][target]
        idx = int(np.argmax(y))
        values[field] = y[idx]
        values[f"{field}_time"] = curve["time"][idx]
    return values


def _driver(row: dict, name: str, schedule: list) -> dict:
    return row | {"inputs": row["inputs"] | {name: schedule}}


def _paired(contract, spec, fit, rows, pairs, curves, driver, target):
    """Compare both real events, then vary the driver alone in the on event."""
    events = {r["trajectory_id"]: r for r in rows}
    by_id = {c["trajectory_id"]: c for c in curves}
    off = [
        _driver(events[p["on"]], driver, events[p["off"]]["inputs"][driver])
        | {"trajectory_id": f"train_toggle_{i}"}
        for i, p in enumerate(pairs)
    ]
    ablation = checks.replay(spec, fit, off, "train", contract)
    metrics = edits.contrasts(pairs, curves, fit["scales"])[target]
    sd = fit["scales"][target]
    resolved = not ablation["reasons"]
    for i, entry in enumerate(metrics["pairs"]):
        on = by_id[entry["on"]]
        reference = by_id[entry["off"]]
        start = entry["start"]
        j = on["time"].index(entry["peak_time"])
        entry.update(
            adequate=edits.adequate({"pairs": [entry]}, sd),
            absolute_peaks={
                k: _peak(by_id[k], target) for k in (entry["off"], entry["on"])
            },
            conditional=None,
            conditional_max_abs=None,
            onset=on["time"][start],
            series={
                "time": on["time"],
                "observed_on": on["observed"][target],
                "observed_off": reference["observed"][target],
                "predicted_on": on["predicted"][target],
                "predicted_off": reference["predicted"][target],
                "conditional": None,
            },
        )
        if ablation["curves"]:
            delta = np.subtract(
                on["predicted"][target], ablation["curves"][i]["predicted"][target]
            )
            entry["conditional"] = float(delta[j])
            entry["series"]["conditional"] = delta.tolist()
            maximum = float(np.max(abs(delta[start:])))
            entry["conditional_max_abs"] = maximum
            resolved &= maximum > edits.POLICY["signal_floor_sd"] * sd
    return metrics | {
        "adequate": edits.adequate(metrics, sd),
        "conditional_reasons": ablation["reasons"],
        "resolved": resolved,
    }


def _reference(contract, spec, fit, rows, reference_params, request, result):
    """Compare the neutralized child against the parent on the same histories."""
    driver, target = request["driver"], request["target"]
    revision = spec["revision"]
    baseline = revision["baseline"]
    neutral = [_driver(r, driver, [baseline] * len(r["time"])) for r in rows]
    # With a constant centered input the added filter stays at zero. Reuse
    # admissible constructor defaults for these coordinates in the parent.
    free = set(revision["free"])
    expected = set(fit["parameters"])
    if set(reference_params) not in (expected, expected - free):
        raise ValueError("Unexpected reference parameter names")
    parent = reference_params | {k: spec["formula"]["parameters"][k] for k in free}
    before = checks.replay(
        spec, fit | {"parameters": parent}, neutral, "train", contract
    )
    after = checks.replay(spec, fit, neutral, "train", contract)
    reasons = sorted(set(before["reasons"] + after["reasons"]))
    report = {
        "reasons": reasons,
        "max_departure_sd": None,
        "event_regressions": None,
        "improved": None,
    }
    if not before["curves"] or not after["curves"]:
        return report
    scales = fit["scales"]
    old = edits.contrasts(request["pairs"], before["curves"], scales)[target]
    departure = max(
        float(np.max(abs(np.subtract(x["predicted"][k], y["predicted"][k])))) / sd
        for x, y in zip(before["curves"], after["curves"], strict=True)
        for k, sd in scales.items()
    )
    regressions = [
        c["trajectory_id"]
        for c in before["curves"]
        if result["by_event"][c["trajectory_id"]]
        > edits.POLICY["event_loss_factor"] * checks.error([c], scales)[0] + 1e-12
    ]
    return report | {
        "max_departure_sd": departure,
        "event_regressions": regressions,
        "improved": result["error_sd"] < old["error_sd"],
        "parent_adequate": edits.adequate(old, scales[target]),
        "parent_error_sd": old["error_sd"],
    }


def measure(
    contract: dict,
    spec: dict,
    params: dict,
    rows: list[dict],
    request: dict,
    reference_params: dict | None = None,
    *,
    substeps: int = 2,
) -> dict:
    """Report numerical and paired behavior separately from scientific admission.

    Use only the fitting subset. Optional reference parameters are the frozen
    parent in the same coordinates. The paired criteria alone do not establish
    eligibility. Apply the full direction and mechanism checks separately.
    """
    driver, target = request["driver"], request["target"]
    pairs = schedule_pairs(rows, driver)
    if not pairs or pairs != request.get("pairs", pairs):
        raise ValueError("Expected all matched fitting pairs in schedule order")
    revision = spec["revision"]
    if (
        driver != revision["driver"]
        or target != revision["target"]
        or target not in contract["targets"]
        or any(r["inputs"][driver][0] != revision["baseline"] for r in rows)
    ):
        raise ValueError("Request differs from the input revision")
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    if params.keys() != formula["parameters"].keys() or not all(
        np.isfinite(v) for v in params.values()
    ):
        raise ValueError("Invalid revision parameters")
    scales = {
        k: max(1e-8, float(np.std(np.concatenate([r["targets"][k] for r in rows]))))
        for k in sorted(contract["targets"])
    }
    fit = {"parameters": params, "scales": scales, "rk4_substeps": substeps}
    report = checks.replay(spec, fit, rows, "train", contract)
    curves = report.pop("curves")
    edges = solver._effective_sources(graph, formula, params)
    report.update(
        effective=driver in _ancestors(target, edges)[1],
        adequate=False,
        resolved=False,
        pairs=[],
        by_event={},
        event_targets={},
        minima={},
        reference=None,
    )
    if not curves and "resolution_unverified" in report["reasons"]:
        # Recover the finer grid solely to expose the failed endpoint. Retain
        # the failure and null aggregate score from the qualification check.
        diagnostic = solver._check_grid(
            graph,
            formula,
            solver._rows(rows, "train"),
            params,
            list(scales),
            np.array(list(scales.values())),
            curves=True,
            substeps=substeps,
        )
        curves = diagnostic.get("curves", [])
    if not curves:
        return report
    for curve in curves:
        key = curve["trajectory_id"]
        loss, scores = checks.error([curve], scales)
        report["by_event"][key] = loss
        report["event_targets"][key] = scores
    minima = {k: min(min(c["predicted"][k]) for c in curves) for k in scales}
    for name, offset in spec["evidence"].get("offsets", {}).items():
        minima[f"{name}-{offset}"] = min(
            float(np.min(np.subtract(c["predicted"][name], r["auxiliaries"][offset])))
            for c, r in zip(curves, rows, strict=True)
        )
    report["minima"] = minima
    report.update(_paired(contract, spec, fit, rows, pairs, curves, driver, target))
    if reference_params is not None:
        report["reference"] = _reference(
            contract,
            spec,
            fit,
            rows,
            reference_params,
            request | {"pairs": pairs},
            report,
        )
    return report
