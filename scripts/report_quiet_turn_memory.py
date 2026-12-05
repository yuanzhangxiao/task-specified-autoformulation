"""Report protected quiet-event and turn fits from sealed training decisions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from html import escape
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.research.memory_turn_constraints import audit_turns
from autoformalism.research.trajectory_shape_revision import measure_shape
from scripts.plot_minimum_cost_repairs import render as plot_forecasts
from scripts.report_automatic_memory import _equation
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_memory_shape_shortlist import PANELS, _panel_score
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_turn_constrained_memory import _forecast, prior


def _curves(
    rows: dict, target: str, models: dict, panel: str, events: Sequence[str]
) -> list[dict]:
    """Rebuild forecasts only for previously scored public training events."""
    names = [
        name
        for name, row in models.items()
        if row.get("model")
        and all(
            "nmse" in (row.get(panel) or {}).get("events", {}).get(event, {})
            for event in events
        )
    ]
    if not names:
        return []
    frames = []
    for event in events:
        if not event.startswith("train_"):
            raise ValueError("Only training panels may appear in this report")
        record = rows[event]
        frames.append(
            {
                "id": event,
                "time": record["time"],
                "observed": record["targets"][target],
                "predictions": {
                    name: _forecast(models[name]["model"], record, target)
                    for name in names
                },
            }
        )
    return frames


def _figure(root: Path, name: str, frames: list, target: str, unit: str) -> str:
    if not frames:
        return ""
    path = root / f"{name}-forecasts.png"
    plot_forecasts(path, frames, target, unit)
    labels = frames[0]["predictions"].keys()
    old = next((label for label in labels if "Turn-only fit" in label), None)
    joint = next((label for label in labels if "matched rates" in label), None)
    change = ""
    if old and joint:
        largest = max(
            np.abs(frame["predictions"][old] - frame["predictions"][joint]).max()
            for frame in frames
        )
        change = (
            " The largest separation between the turn-only fit and its refit with "
            f"quiet constraints at the same rates is {number(largest)} {escape(unit)}."
        )
    return (
        f"<figure><img src='{path.name}' alt='{escape(target)} forecasts and signed "
        f"errors on {name} events'><figcaption>Residuals are forecast minus "
        "observation. Every curve begins at the measured initial target."
        f"{change}</figcaption>"
        "</figure>"
    )


def _turns(bounds: Sequence[dict], frames: list[dict], unit: str) -> str:
    if not bounds or not frames:
        return ""
    events = {frame["id"]: frame for frame in frames}
    predictions = next(iter(events.values()))["predictions"]
    rows = []
    for label in predictions:
        observed = {e: frame["predictions"][label] for e, frame in events.items()}
        for item in audit_turns(bounds, observed)["rows"]:
            event = item["event"]
            time = events[event]["time"]
            start, end = (number(time[item[n]]) for n in ("first", "last"))
            required = ("≥ " if item["sign"] == 1 else "≤ ") + number(
                item["sign"] * item["minimum_change"]
            )
            rows.append(
                [
                    event,
                    f"{start} → {end}",
                    label,
                    number(item["observed_change"]),
                    required,
                    number(item["forecast_change"]),
                    "Pass" if item["passed"] else "Fail",
                ]
            )
    return (
        f"<h2>Required rises and falls</h2><p>Changes are in {escape(unit)}. "
        "The signed inequalities use the measured endpoint changes and the "
        "existing turn tolerance. Each value below comes from an ODE rollout.</p>"
        + _table(
            [
                "Fitting event",
                "Time",
                "Model",
                "Observed",
                "Required",
                "Forecast",
                "Check",
            ],
            rows,
        )
    )


def _quiet(frames: list[dict], tolerance: float, unit: str) -> str:
    if not frames:
        return ""
    rows = []
    for frame in frames:
        y = np.asarray(frame["observed"])
        for label, p in frame["predictions"].items():
            span, error = float(np.ptp(p)), float(np.max(np.abs(p - y)))
            rows.append(
                [
                    frame["id"],
                    label,
                    number(np.ptp(y)),
                    number(span),
                    number(error),
                    number(tolerance - max(span, error)),
                    "Pass" if span <= tolerance and error <= tolerance else "Fail",
                ]
            )
    return (
        f"<h2>Protected quiet events</h2><p>The observed range identifies a quiet "
        f"fitting event. The forecast must remain within {number(tolerance)} "
        f"{escape(unit)} of each observation, and its total range must stay within "
        "that same tolerance. Margin is the smaller distance to the two limits. "
        "The check uses full precision.</p>"
        + _table(
            [
                "Fitting event",
                "Model",
                "Observed range",
                "Forecast range",
                "Maximum pointwise error",
                "Margin",
                "Check",
            ],
            rows,
        )
    )


def _selection_witnesses(frames: list[dict], scale: float, unit: str) -> str:
    """Expose the size of event-level range, recovery and extremum errors."""
    entries = []
    for frame in frames:
        for label, prediction in frame["predictions"].items():
            score = measure_shape(frame["time"], frame["observed"], prediction, scale)
            measured = score["witnesses"]
            for check, quantity in (
                ("excursion", "range"),
                ("late_change", "late_change"),
            ):
                if score["features"][check] is False:
                    entries.append(
                        [frame["id"], label, check.replace("_", " ")]
                        + [
                            number(measured[f"{prefix}_{quantity}"])
                            for prefix in ("observed", "predicted")
                        ]
                        + [number(measured["level_tolerance"])]
                    )
            if (
                score["features"]["turn_magnitude"] is False
                and measured["turn_level_errors"]
            ):
                for obs, pred in zip(
                    measured["observed_turns"], measured["predicted_turns"], strict=True
                ):
                    if abs(obs["level"] - pred["level"]) > measured["level_tolerance"]:
                        entries.append(
                            [
                                frame["id"],
                                label,
                                f"{obs['kind']} near time {number(obs['time'])}",
                                number(obs["level"]),
                                number(pred["level"]),
                                number(measured["level_tolerance"]),
                            ]
                        )
    if not entries:
        return ""
    return (
        f"<details><summary>Missed selection features in {escape(unit)}</summary>"
        + _table(
            ["Event", "Forecast", "Quantity", "Observed", "Predicted", "Error allowed"],
            entries,
        )
        + "</details>"
    )


def _model_table(models: dict) -> str:
    scores = []
    for label, row in models.items():
        scores.append(
            [label, ", ".join(row.get("drivers", [])) or "—"]
            + [_panel_score(row, panel) for panel in PANELS]
        )
    failures = []
    for label, row in models.items():
        for panel in PANELS:
            for e, record in (row.get(panel) or {}).get("events", {}).items():
                missed = [
                    key.replace("_", " ")
                    for key, passed in record.get("features", {}).items()
                    if passed is False
                ]
                if missed or "error" in record:
                    failures.append(
                        [
                            label,
                            panel.capitalize(),
                            e,
                            record.get("error") or ", ".join(missed),
                        ]
                    )
    detail = ""
    if failures:
        detail = (
            "<details><summary>Missed checks by event</summary>"
            + _table(["Model", "Training panel", "Event", "Missed"], failures)
            + "</details>"
        )
    return (
        "<h2>Whole-event forecasts</h2><p>Scores give mean event NMSE followed by "
        "passed / applicable shape checks. A dash denotes an unscored panel.</p>"
        + _table(
            ["Model", "Memory driver", "Fitting", "Selection", "Confirmation"], scores
        )
        + detail
    )


def _model_label(row: dict) -> str:
    """Name a forecast from its declared inputs and fitted rates."""
    model = row["model"]
    if model.get("kind") != "lag":
        return "Scalar"
    return f"{', '.join(model['drivers'])} memory (decay {number(model['decay'])})"


def _display_models(summary: dict) -> dict:
    ids = {}
    labels = {
        "Scalar parent": "Scalar parent",
        "Earlier turn-only fit": "Turn-only fit",
        "Quiet + turn at matched rates": "Joint fit (matched rates)",
        "Closest joint fit on selection": "Joint candidate",
        "Selected": "Selected",
        "Previous selection": "Earlier selection",
    }
    for role, label in labels.items():
        key = summary["display"].get(role)
        if key and key in summary["rows"]:
            ids.setdefault(key, []).append(label)
    models = {}
    for key, names in ids.items():
        if "Selected" in names and "Earlier selection" in names:
            names.remove("Earlier selection")
        models[" / ".join(names)] = summary["rows"][key]
    return models


def _decisions(summary: dict) -> str:
    methods = {"turn_only": "Turn constraints", "joint": "Quiet and turn constraints"}
    rows = []
    for arm, info in summary["comparison"].items():
        outcome = info["reason"].replace("_", " ")
        winner = summary["rows"].get(info["selected"])
        rows.append(
            [
                methods[arm],
                len(info["strict"]),
                len(info["improvements"]),
                outcome,
                _model_label(winner) if winner else "—",
            ]
        )
    return _table(
        [
            "Fitting constraints",
            "Strict",
            "Protected improvements",
            "Outcome",
            "Returned",
        ],
        rows,
    )


def _coverage(summary: dict) -> str:
    """Count solver work, proof-based eliminations and selection witnesses."""
    work = summary["work"]
    roster = summary["families"]
    if not roster:
        return (
            "<p>The upstream search supplied no parent and driver combinations "
            "for the memory refit. Zero new rate pairs were evaluated.</p>"
        )
    rows = []
    for family in roster.values():
        role = (
            "Eligible"
            if "minimum" in summary["starts"][family["start"]]["roles"]
            else "Comparison"
        )
        counts = family["operations"]
        verified = sum(family["screen"].values())
        statuses = ", ".join(
            f"{k.replace('_', ' ')} {v}" for k, v in sorted(family["statuses"].items())
        )
        rows.append(
            [
                family["driver"],
                role,
                family["rate_pairs"],
                counts.get("family_exclusion", 0),
                counts.get("reuse_optimum", 0),
                counts.get("fit", 0),
                verified,
                family["screen"].get("evaluate_selection", 0),
                statuses,
            ]
        )
    detail = _table(
        [
            "Memory driver",
            "Parent",
            "Rate pairs",
            "Ruled out by proof",
            "Reused optimum",
            "Refits attempted",
            "Verified vectors",
            "Advanced",
            "Solver outcomes",
        ],
        sorted(rows),
    )
    outcomes = Counter()
    for family in roster.values():
        outcomes.update(family["statuses"])
    html = [
        "<h2>Where the earlier checks saved work</h2>",
        f"<p>Of {work['rate_pairs']} rate pairs, the constant-input proof excluded "
        f"{work['skipped_by_proof']} and {work['reused_optima']} reused an optimum "
        f"that met the quiet constraints. The other {work['joint_fit_calls']} "
        "required a fit. Solver outcomes below distinguish verified coefficients "
        "from unresolved numerical runs.</p>",
        f"<p>The fitting-event screen advanced {work['advanced']} of "
        f"{work['verified_endpoints']} verified vectors for "
        f"{work['new_selection_forecasts']} selection-event forecasts. The exhaustive "
        f"audit added {work['audit_only_selection_forecasts']} forecasts and verified "
        "the same qualification decisions. Rechecking archived turn-only controls cost "
        f"{work['control_rescore_forecasts']} forecasts.</p>",
        detail,
        f"<p>The numerical feasibility check reported an empty set at "
        f"{outcomes['conditional_lp_infeasible']} fixed-rate cells. "
        f"{outcomes['unresolved']} cells remained unresolved. The exhaustive "
        "selection comparison covers the verified fitted vectors. Only the "
        "constant-input proof rules out a driver at every rate and coefficient.</p>",
    ]
    failures = Counter(
        tuple(pair) for misses in summary["failures"].values() for pair in misses
    )
    if failures:
        html.append("<h3>Why fitting-screen survivors missed selection checks</h3>")
        html.append(
            _table(
                ["Selection event", "Feature", "Vectors missing feature"],
                [
                    [event, feat.replace("_", " "), count]
                    for (event, feat), count in sorted(failures.items())
                ],
            )
        )
        html.append("<p>A vector can miss several checks on the same event.</p>")
    return "".join(html)


def render(root: Path, public: Path, summary: dict) -> None:
    """Show audited training outcomes, equations, witnesses and held-event forecasts."""
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Fitting memory under quiet-event and turn constraints</title>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>Can one memory preserve quiet levels and reproduce turns?</h1>"
        f"<p>Public task <code>{escape(summary['task'])}</code></p>"
    ]
    if summary["status"] != "complete":
        html.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    else:
        html.extend(
            [
                "<h2>Training decision</h2>",
                _decisions(summary),
                "<p>Both searches use the same equation families, rate grid and "
                "shape thresholds. The joint fit enforces quiet fitting events "
                "that the scalar parent passed, alongside the required signed "
                "changes. The selection rule still protects every previously "
                "passing feature. Confirmation uses four separate training events "
                "after the decisions have been recorded.</p>",
            ]
        )
        html.append(_coverage(summary))
        models = _display_models(summary)
        if models:
            html.extend(_illustrations(root, public, summary, models))
        else:
            html.append("<p>The upstream roster supplied no model for comparison.</p>")

    (root / "REPORT.html").write_text(
        "".join(html) + "</body></html>", encoding="utf-8"
    )


def _illustrations(root: Path, public: Path, summary: dict, models: dict) -> list[str]:
    data = prior.fixed.pilot.load_rows(public, "train")
    target, unit, bounds = summary["target"], summary["unit"], summary["bounds"]
    starts = {row["start"] for row in models.values()}
    quiet = {
        item["event"]: item["tolerance"]
        for start in starts
        for item in summary["quiet"][start]
    }
    observed = sorted(set(quiet) | {r["event"] for r in bounds})
    frames = _curves(data, target, models, "fitting", observed)
    content = [_model_table(models)]
    for tol in sorted(set(quiet.values())):
        applicable = [f for f in frames if quiet.get(f["id"]) == tol]
        content.append(_quiet(applicable, tol, unit))
    if bounds:
        content.append(_turns(bounds, frames, unit))
    if frames:
        content.append("<h2>Fitting events used in the constraints</h2>")
        content.append(_figure(root, "fitting", frames, target, unit))
    for panel in ("selection", "confirmation"):
        events = summary["events"][panel]
        later = _curves(data, target, models, panel, events)
        if later:
            content.append(f"<h2>{panel.capitalize()} events</h2>")
            content.append(_figure(root, panel, later, target, unit))
            if panel == "selection":
                content.append(_selection_witnesses(later, summary["scale"], unit))
    content.append("<h2>Fitted equations</h2>")
    spec = read_seal(public / "specification.json")
    descriptions = {}
    for line in spec.get("public_prompt", "").splitlines():
        name, sep, detail = line.removeprefix("- ").partition("(t):")
        if sep:
            descriptions[name] = detail.strip()
    channels = [["Observed target", target, descriptions.get(target, "—")]]
    channels.extend(
        ["Supplied input", name, descriptions.get(name, "—")]
        for name in spec["external_inputs"]
    )
    content.append(_table(["Role", "Symbol", "Public description"], channels))
    content.append(
        "<p>Time is on the supplied event grid. In each memory equation the "
        "additional state contributes to the target derivative. Its physical "
        "identity remains open.</p>"
    )
    for label, row in models.items():
        if model := row.get("model"):
            content.append(
                f"<h3>{escape(label)}</h3><pre>{escape(_equation(model))}</pre>"
            )
    return content
