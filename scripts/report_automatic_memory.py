"""Render the training-only comparison of scalar repairs and one-state memory."""

from __future__ import annotations

from html import escape
from pathlib import Path

from scripts.audit_public_cstr_discovery import format_equation
from scripts.plot_minimum_cost_repairs import render as plot_forecasts
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table


def _equation(model: dict) -> str:
    """Use the physical-unit coefficients of the forecast that was scored."""
    rhs = format_equation(model["terms"]).split(" = ", 1)[1] or "0"
    y = model["target"]
    if model.get("kind") != "lag":
        return f"d{y}/dt = {rhs}\n{y}(0) = observed {y}(0)"
    z, u = model["latent_state"], model["drivers"][0]
    c = model["input_centers"][0]
    return (
        f"d{y}/dt = {rhs} + {z}\n"
        f"d{z}/dt = {model['gain']:.6g} ({u} - ({c:.6g})) - "
        f"{model['decay']:.6g} {z}\n"
        f"{y}(0) = observed {y}(0),  {z}(0) = {model['latent_initial']:.6g} "
        "(shared across events)"
    )


def _assessment(row: dict, stage: str) -> str:
    panel = row.get(stage) or {}
    if panel.get("mean_nmse") is None:
        return (
            "Failed"
            if panel.get("events") or "failed" in panel.get("status", "")
            else "—"
        )
    missed = sum(
        value is False
        for event in panel["events"].values()
        for value in event["features"].values()
    )
    return f"{number(panel['mean_nmse'])} / {missed}"


def _witnesses(receipt: dict, unit: str) -> str:
    witnesses = receipt["witnesses"]
    holds = receipt["holds_examined"]
    if receipt["status"] == "assumptions_unverified":
        return "<p>Input interpolation or observation noise was unverified.</p>"
    explanation = (
        "<p>With every supplied input held constant, a deterministic, time-invariant, "
        "first-order scalar equation with unique solutions can only rise, fall or "
        "remain "
        "constant. A measured rise and fall on the same hold forces an error of at "
        "least "
        "half the smaller change at some recorded time. This bound concerns the "
        "largest "
        "absolute error on the hold. A small whole-event NMSE is still possible.</p>"
        f"<p>The search examined {holds} constant-input intervals on fitting events. "
        f"{sum(w['material'] for w in witnesses)} exceeded the nomination threshold "
        f"of {number(receipt['min_uniform_error'])} "
        f"{escape(unit) or 'target units'}.</p>"
    )
    shown = [w for w in witnesses if w["material"]] or witnesses[:1]
    if not shown:
        return explanation

    def change(pair: dict) -> str:
        a, b = map(number, pair["values"])
        t, s = map(number, pair["times"])
        return f"{a} → {b} (t = {t} → {s})"

    return explanation + _table(
        [
            "Event",
            "Time interval",
            "Recorded rise",
            "Recorded fall",
            f"Error lower bound ({unit or 'target units'})",
        ],
        [
            [
                w["event"],
                " to ".join(map(number, w["interval_times"])),
                change(w["rise"]),
                change(w["fall"]),
                number(w["max_error_lower_bound"]),
            ]
            for w in shown
        ],
    )


def render(root: Path, summary: dict, panels: list) -> None:
    """Create an HTML report and, when available, a plot from scored training rows."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "REPORT.html"
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Automatic memory revision</title><style>{STYLE}</style></head><body>",
        "<h1>Automatic memory revision</h1>",
        f"<p>Public task <code>{escape(summary['task'])}</code></p>",
    ]
    if summary["status"] == "unsupported":
        reason = escape(summary["reason"].replace("_", " "))
        parts.append(
            f"<p>The search abstained with the condition “{reason}”.</p></body></html>"
        )
        path.write_text("".join(parts), encoding="utf-8")
        return
    target, unit = summary["target"], summary["unit"]
    starts, rows = summary.get("starts", {}), summary.get("actions", {})
    choice = summary.get("choice") or {}
    reason = choice.get("reason") or summary["status"]
    selected = choice.get("selected")
    labels = {}
    for i, key in enumerate(sorted({r["start"] for r in rows.values()}), 1):
        roles = starts.get(key, {}).get("roles", [])
        roles_text = {
            "original_control": "Original scalar",
            "minimum": "Minimum-cost scalar",
        }
        labels[key] = (
            " / ".join(roles_text[r] for r in roles if r in roles_text) or f"Start {i}"
        )

    def operation(row: dict) -> str:
        if row["kind"] == "lag":
            return "Memory driven by " + (row.get("driver") or row["drivers"][0])
        return {"retain": "Retain coefficients", "scalar": "Refit coefficients"}[
            row["kind"]
        ]

    def name(row: dict) -> str:
        return f"{labels[row['start']]} · {operation(row)}"

    row_ids = sorted(
        rows,
        key=lambda k: (
            labels[rows[k]["start"]],
            {"retain": 0, "scalar": 1, "lag": 2}[rows[k]["kind"]],
            operation(rows[k]),
        ),
    )
    decision = (
        f"<strong>{escape(name(rows[selected]))}.</strong>"
        if selected in rows
        else "<strong>No candidate was selected.</strong>"
    )
    outcomes = {
        "retained_parent": "No upgrade qualified. The previous scalar fit was "
        "retained as a fallback. Strict acceptance remains open.",
        "no_qualified_parent": "The training criteria yielded no qualifying "
        "starting equation.",
        "protected_improvement": "The revision repaired a measured shape error "
        "while preserving previously passing checks.",
        "strict_adequacy": "The selected forecast passed the strict training criteria.",
    }
    outcome = escape(outcomes.get(reason, reason.replace("_", " ")))
    parts.extend(
        [
            f"<p>{decision} {outcome}</p>",
            "<h2>What triggered the search?</h2>",
            _witnesses(summary["trigger"], unit),
        ]
    )
    if rows:
        lags = [r for r in rows.values() if r["kind"] == "lag"]
        fitted = [r for r in lags if "model" in r]
        parts.append("<h2>Matched comparison</h2>")
        if fitted:
            fixed_turns = sum(r["turns_reproduced"] for r in fitted)
            parts.append(
                f"<p>The search fitted {len(fitted)} of {len(lags)} nominated "
                f"one-state memory equations. {fixed_turns} reproduced both "
                "directions on every material fitting hold. Each declared input "
                "was tried as the driver in turn. Each memory decays exponentially "
                "and adds a term to the target derivative. Its equation family and "
                "the search budget were specified in advance.</p>"
            )
        else:
            reason = escape(summary.get("nomination_reason", "").replace("_", " "))
            parts.append(
                f"<p>No memory equation was fitted. Nomination ended "
                f"with the outcome “{reason}”.</p>"
            )
        parts.extend(
            [
                "<p>Each score shows mean event NMSE / number of failed shape checks. "
                "Fitting (F), selection (S) and confirmation (C) use separate "
                "training events. "
                "Confirmation was scored after the choice. A dash means no score is "
                "available. "
                "The turn column counts material fitting-event holds where the "
                "forecast rises "
                "and falls in the observed directions over the two witness "
                "intervals.</p>",
                _table(
                    [
                        "Starting equation",
                        "Action",
                        "Edit cost",
                        "F",
                        "S",
                        "C",
                        "Turns",
                        "Decision",
                    ],
                    [
                        [
                            labels[r["start"]],
                            operation(r),
                            r["cost"],
                            *(
                                _assessment(r, p)
                                for p in ("fitting", "selection", "confirmation")
                            ),
                            f"{sum(h['reproduces_both'] for h in r['holds'])}"
                            f"/{len(r['holds'])}"
                            if r.get("holds")
                            else "—",
                            "Selected" if k == selected else "",
                        ]
                        for k in row_ids
                        for r in [rows[k]]
                    ],
                ),
            ]
        )
        if selected in rows:
            parts.extend(
                [
                    "<h2>Selected equation</h2>",
                    f"<pre>{escape(_equation(rows[selected]['model']))}</pre>",
                ]
            )
        diagnostic = choice.get("diagnostic_lag")
        if diagnostic in rows:
            d = rows[diagnostic]
            parts.append(
                f"<h2>Lowest-error diagnostic memory</h2><p>{escape(name(d))} "
                "had the lowest sum of mean fitting and selection NMSE among "
                "memories fitted to the eligible starting equations. Signed changes "
                f"over the intervals are in {escape(unit) or 'target units'}.</p>"
            )
            parts.append(
                _table(
                    [
                        "Training event",
                        "Observed rise",
                        "Forecast rise",
                        "Observed fall",
                        "Forecast fall",
                        "Largest absolute error on hold",
                    ],
                    [
                        [
                            h["event"],
                            *(
                                number(h.get(k))
                                for k in (
                                    "observed_rise",
                                    "predicted_rise",
                                    "observed_fall",
                                    "predicted_fall",
                                    "worst_abs_error",
                                )
                            ),
                        ]
                        for h in d["holds"]
                    ],
                )
            )
        parts.append("<details><summary>All fitted equations</summary>")
        for k in row_ids:
            if rows[k].get("model"):
                parts.extend(
                    [
                        f"<h3>{escape(name(rows[k]))}</h3>",
                        f"<pre>{escape(_equation(rows[k]['model']))}</pre>",
                    ]
                )
        parts.append("</details>")
    if panels:
        plot_forecasts(root / "training-forecasts.png", panels, target, unit)
        parts.append(
            "<h2>Training trajectories</h2><figure><img src='training-forecasts.png' "
            "alt='Observed training trajectories, competing forecasts and signed "
            "errors'>"
            "<figcaption>Errors are forecast minus observation. When the parent "
            "is retained, its curve also gives the selected forecast.</figcaption>"
            "</figure>"
        )
    mechanism = summary.get("public_mechanisms", {})
    if mechanism.get("requirements"):
        parts.append("<h2>Public mechanism requirements</h2>")
        parts.extend(f"<p>{escape(r['text'])}</p>" for r in mechanism["requirements"])
        parts.append(
            "<p>The fitted terms have no declared physical role assignment. "
            "Mechanism verification remains unresolved.</p>"
        )
    parts.append(
        "<p>This training experiment evaluates a bounded family of one-state repairs. "
        "It supplies evidence for the revision rule. Generalization across tasks and "
        "held-out test performance require separate evaluation.</p></body></html>"
    )
    path.write_text("".join(parts), encoding="utf-8")
