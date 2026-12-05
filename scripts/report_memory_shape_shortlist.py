"""Show how training-shape shortlists change memory-model selection."""

from __future__ import annotations

from html import escape
from pathlib import Path

from scripts.plot_minimum_cost_repairs import render as plot_forecasts
from scripts.report_automatic_memory import _equation
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_turn_constrained_memory import _forecast, prior

POLICY_NAMES = {
    "single": "Lowest fitting NMSE",
    "loss_only": "Lowest fitting NMSEs",
    "shape": "Shape shortlist",
    "full": "All fitted profiles",
    "safe": "Proof-based screen",
}
PANELS = ("fitting", "selection", "confirmation")


def _panel_score(row: dict, panel: str) -> str:
    """Show whole-event NMSE and the count of applicable checks passed."""
    scored = row.get(panel) or {}
    if scored.get("mean_nmse") is None:
        return "Forecast failure" if scored.get("events") else "—"
    checks = [
        status
        for event in scored["events"].values()
        for status in event["features"].values()
        if status is not None
    ]
    return f"{number(scored['mean_nmse'])} · {sum(checks)}/{len(checks)}"


def _name(row: dict, starts: dict) -> str:
    roles = starts[row["start"]]["roles"]
    parent = "Minimum-cost scalar" if "minimum" in roles else "Original scalar"
    model = row.get("model") or {}
    drivers = row.get("drivers") or model.get("drivers")
    if not drivers:
        return parent
    return f"{parent}, {', '.join(drivers)} memory (decay {number(model.get('decay'))})"


def _comparison(root: Path, public: Path, summary: dict) -> str:
    """Plot matched forecasts. Choose every diagnostic from fitting/selection."""
    rows = summary["rows"]
    arm = "constrained"
    policy = summary["policies"][arm]["shape"]
    shape = policy.get("diagnostic")
    models = {}
    if policy.get("selected") in rows:
        models["Selected"] = policy["selected"]
    if shape in rows:
        family = summary["families"][rows[shape]["source"]]
        single = family["arms"][arm]["single"]
        if isinstance(single, list):
            single = next(iter(single), None)
        if single in rows:
            models["Single diagnostic"] = single
        models["Shape diagnostic"] = shape
    if not models:
        return ""

    out = ["<h2>Forecasts from the constrained arm</h2>"]
    if shape in rows:
        out.append(
            "<p>The two diagnostic forecasts use the same scalar parent, memory "
            "driver and turn constraints. Fitting and selection events determined "
            "the shape diagnostic. The selected forecast shows the promotion "
            "decision for the shape shortlist.</p>"
        )
        if models.get("Single diagnostic") == shape:
            out.append(
                "<p><strong>Both policies retained the identical diagnostic "
                "forecast.</strong> Their predictions share one curve below.</p>"
            )
    out.append(
        _table(
            ["Forecast", "Equation family", "F", "S", "C"],
            [
                [label, _name(rows[key], summary["starts"])]
                + [_panel_score(rows[key], p) for p in PANELS]
                for label, key in models.items()
            ],
        )
    )
    out.append(
        "<p>Each cell gives mean event NMSE and passing / applicable shape checks. "
        "A dash denotes an unscored panel.</p>"
    )
    counts = []
    for label, key in models.items():
        for panel in PANELS:
            for event, result in (rows[key].get(panel) or {}).get("events", {}).items():
                failed = [
                    n.replace("_", " ")
                    for n, v in result.get("features", {}).items()
                    if v is False
                ]
                if failed:
                    counts.append(
                        [label, panel.capitalize(), event, ", ".join(sorted(failed))]
                    )
    if counts:
        out.append(
            _table(["Forecast", "Training panel", "Event", "Missed checks"], counts)
        )
    unique = {}
    for label, key in models.items():
        unique.setdefault(key, []).append(label)
    data = prior.fixed.pilot.load_rows(public, "train")
    for panel in ("selection", "confirmation"):
        ids = summary["events"][panel]
        curves = {
            key: " / ".join(labels)
            for key, labels in unique.items()
            if rows[key].get("model")
            and all(
                "nmse" in (rows[key].get(panel) or {}).get("events", {}).get(e, {})
                for e in ids
            )
        }
        if not curves or not ids:
            continue
        target = summary["target"]
        panels = [
            {
                "id": e,
                "time": data[e]["time"],
                "observed": data[e]["targets"][target],
                "predictions": {
                    label: _forecast(rows[key]["model"], data[e], target)
                    for key, label in curves.items()
                },
            }
            for e in ids
        ]
        image = f"{panel}-forecasts.png"
        plot_forecasts(root / image, panels, target, summary["unit"])
        out.append(
            f"<figure><img src='{image}' alt='Observed and forecast trajectories "
            f"and residuals on {panel} events'><figcaption>{panel.capitalize()} "
            "events. Residuals are forecast minus observation.</figcaption></figure>"
        )
    out.append("<details><summary>Equations used for the forecasts</summary>")
    for key, labels in unique.items():
        if model := rows[key].get("model"):
            out.append(
                f"<h3>{escape(' / '.join(labels))}</h3>"
                f"<pre>{escape(_equation(model))}</pre>"
            )
    return "".join(out) + "</details>"


def _family_counts(families: dict, starts: dict) -> str:
    entries = []
    for family in families.values():
        minimum = "minimum" in starts[family["start"]]["roles"]
        for arm, fits in family["arms"].items():
            counts = fits["counts"]
            entries.append(
                [
                    "Minimum-cost" if minimum else "Original",
                    family["driver"],
                    arm.capitalize(),
                    counts["cells"],
                    counts["distinct_models"],
                    counts["frontier"],
                    counts["nominated_per_policy"],
                ]
            )
    if not entries:
        return ""
    return (
        "<details><summary>Profile counts by parent, driver and method</summary>"
        + _table(
            [
                "Scalar parent",
                "Memory driver",
                "Fit",
                "Verified rate cells",
                "Distinct fits",
                "Nondominated on F",
                "Slots per shortlist",
            ],
            sorted(entries),
        )
        + "</details>"
    )


def _different_nominees(summary: dict) -> str:
    """Illustrate added breadth within a single family, chosen using F only."""
    items = sorted(summary["families"].items(), key=lambda p: (p[1]["driver"], p[0]))
    for _, family in items:
        fits = family["arms"]["constrained"]
        if "minimum" not in summary["starts"][family["start"]]["roles"]:
            continue
        if set(fits["shape"]) == set(fits["loss_only"]):
            continue
        rows = []
        for k in dict.fromkeys(fits["single"] + fits["loss_only"] + fits["shape"]):
            row = summary["rows"][k]
            rows.append(
                [
                    ", ".join(
                        POLICY_NAMES[p]
                        for p in ("single", "loss_only", "shape")
                        if k in fits[p]
                    ),
                    number(row["feedback"]),
                    number(row["decay"]),
                    *[_panel_score(row, panel) for panel in PANELS],
                ]
            )
        return (
            "<h2>Where equal shortlist budgets nominated different profiles</h2>"
            "<p>This example uses the first memory driver in alphabetical order "
            "whose constrained fits from an eligible starting equation were "
            "nominated differently on F. Its driver is "
            f"<strong>{escape(family['driver'])}</strong>. Each pair of rates "
            "fixes the target feedback coefficient and the hidden-state decay. "
            "Panel scores give NMSE and passing / applicable checks.</p>"
            + _table(
                ["Included by", "Target feedback", "Memory decay", "F", "S", "C"], rows
            )
        )
    return ""


def render(root: Path, public: Path, summary: dict) -> None:
    """Render the recorded decisions and plot only previously scored training panels."""
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Shape shortlists for memory fits</title><style>{STYLE}</style>"
        "</head><body><h1>Does retaining more rate profiles repair the forecast?</h1>",
        f"<p>Public task <code>{escape(summary['task'])}</code></p>",
    ]
    if summary["status"] == "complete":
        rows, audit = summary["rows"], summary["audit"]
        decisions = []
        for arm, policies in summary["policies"].items():
            for name, display in POLICY_NAMES.items():
                policy = policies[name]
                selected = policy.get("selected")
                decisions.append(
                    [
                        arm.capitalize(),
                        display,
                        len(policy["profile_ids"]),
                        policy["selection_events"],
                        len(policy["strict"]),
                        len(policy["improvements"]),
                        policy["reason"].replace("_", " "),
                        _name(rows[selected], summary["starts"])
                        if selected in rows
                        else (selected or "—"),
                    ]
                )
        html.extend(
            [
                "<h2>What the search selected</h2>",
                *[
                    f"<p><strong>{escape(arm.capitalize())} fits.</strong> "
                    "The shape shortlist advanced "
                    f"{len(policy['shape']['profile_ids'])} profiles. Its decision was "
                    f"“{escape(policy['shape']['reason'].replace('_', ' '))}”. "
                    f"The full grid search returned "
                    f"“{escape(policy['full']['reason'].replace('_', ' '))}”.</p>"
                    for arm, policy in summary["policies"].items()
                ],
                "<p>Each rate pair gives one set of fitted coefficients. "
                "Each policy uses fitting events (F) to choose profiles to advance "
                "to selection events (S). Confirmation events (C) are scored after "
                "that choice. F, S and C are all training data.</p>",
                "<p>Within each parent, driver and fitting method, the shape policy "
                "keeps the lowest fitting NMSE. Up to two other profiles can advance "
                "when they offer a tradeoff in fitting error, reproducing witnessed "
                "turns, passing shape checks or preserving the parent's successes. "
                "The loss-only shortlist gets the same number of slots.</p>",
                _table(
                    [
                        "Fit",
                        "Policy",
                        "Profiles",
                        "Selection event forecasts",
                        "Strict passes",
                        "Protected improvements",
                        "Outcome",
                        "Selected equation",
                    ],
                    decisions,
                ),
                "<h2>Coverage of the fitted rate grid</h2>",
                "<p>The full comparison evaluates every successful profile on the "
                "specified rate grid. Several profiles can represent the same equation "
                "with different coefficients. Agreement concerns this finite set.</p>",
                _table(
                    [
                        "Fit",
                        "Full profiles",
                        "Screened profiles advanced",
                        "Loss shortlist matches full",
                        "Shape shortlist matches full",
                        "Proof-based screen matches full",
                        "Qualifying profiles missed by shape",
                    ],
                    [
                        [
                            arm.capitalize(),
                            a["full_fits"],
                            a["safe_fits"],
                            a["loss_matches_full"],
                            a["shape_matches_full"],
                            a["safe_matches_full"],
                            len(a["missed_by_shape"]),
                        ]
                        for arm, a in audit.items()
                    ],
                ),
            ]
        )
        work = summary["work"]
        html.append(
            f"<p>The fitting stage checked {work['refitted_rate_pairs']} rate pairs "
            f"across {work['parent_driver_families']} parent and driver combinations. "
            f"The two fitting methods yielded {work['distinct_profile_endpoints']} "
            "distinct profiles as counted within each family and method. Across the "
            f"three bounded policies, {work['bounded_union']} profiles were sent to "
            "selection. Checking the remainder for the full comparison required "
            f"{work['audit_extra_selection_events']} additional event forecasts. "
            "The two fits used the same grid regardless of shortlist size.</p>"
        )
        reasons = sorted({k for a in audit.values() for k in a["screen_dispositions"]})
        html.append(
            _table(
                ["Fit", *[k.replace("_", " ").capitalize() for k in reasons]],
                [
                    [
                        arm.capitalize(),
                        *[a["screen_dispositions"].get(k, 0) for k in reasons],
                    ]
                    for arm, a in audit.items()
                ],
            )
        )
        html.append(_family_counts(summary["families"], summary["starts"]))
        if work["distinct_profile_endpoints"]:
            if not any(
                p["full"]["strict"] or p["full"]["improvements"]
                for p in summary["policies"].values()
            ):
                html.append(
                    "<p><strong>No fitted profile passed the promotion rule "
                    "in either arm.</strong></p>"
                )
        else:
            html.append(
                "<p><strong>No new memory profiles were generated.</strong> "
                "An empty roster gives no evidence about the ability of a "
                "shortlist to retain good fits.</p>"
            )
        html.append(_different_nominees(summary))
        html.append(_comparison(root, public, summary))
    else:
        reason = summary.get("reason", summary["status"]).replace("_", " ")
        html.append(f"<p>{escape(reason)}.</p>")
    (root / "REPORT.html").write_text(
        "".join(html) + "</body></html>", encoding="utf-8"
    )
