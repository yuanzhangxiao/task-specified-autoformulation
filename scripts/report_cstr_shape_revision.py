"""Display frozen CSTR shape-revision decisions and whole-event forecasts."""

from __future__ import annotations

import argparse
import math
from html import escape
from itertools import pairwise
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table

DEFAULT = Path(__file__).resolve().parents[1] / "output/cstr-shape-revision-v1"
COLORS = ("#9f501c", "#00756e", "#714b8e", "#38699a")
DASHES = ("--", "-.", ":", (0, (5, 1, 1, 1)))
PLOT_COLUMNS = 2


def _plot_events(
    path: Path,
    events: dict,
    labels: dict[str, str],
) -> None:
    """Plot the complete temperature curves on matched axes for each event."""
    if not events:
        raise ValueError("Need at least one event to plot")
    cols = min(PLOT_COLUMNS, len(events))
    rows = math.ceil(len(events) / cols)
    fig = Figure(figsize=(5.2 * cols, 2.9 * rows + 0.3), constrained_layout=True)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    legend_handles = {}
    for ax, (eid, row) in zip(axes, sorted(events.items()), strict=False):
        t, y = row["time"], row["observed"]
        if (
            len(t) < 2
            or len(t) != len(y)
            or not all(math.isfinite(x) for x in (*t, *y))
            or any(x >= z for x, z in pairwise(t))
        ):
            raise ValueError(
                f"Expected aligned finite temperature measurements in {eid}"
            )
        (observed_line,) = ax.plot(t, y, color="#1a2936", lw=1.9, label="Observed")
        legend_handles["Observed"] = observed_line
        for idx, (key, name) in enumerate(labels.items()):
            yhat = row["predictions"].get(key)
            if yhat is None:
                continue
            if len(yhat) != len(t) or not all(math.isfinite(x) for x in yhat):
                raise ValueError(f"Invalid forecast series in {eid} for {key}")
            (line,) = ax.plot(
                t,
                yhat,
                color=COLORS[idx % len(COLORS)],
                ls=DASHES[idx % len(DASHES)],
                lw=1.7,
                label=name,
            )
            legend_handles[name] = line
        ax.set(title=eid, xlabel="Time (public grid)", ylabel="Temperature (K)")
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(events) :]:
        ax.set_visible(False)
    fig.legend(
        legend_handles.values(),
        legend_handles,
        loc="outside upper center",
        ncols=min(3, len(legend_handles)),
        frameon=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor="white")


def _row(events: dict, key: str) -> tuple:
    """Count all expected events and form a mean only for a complete roster."""
    scores = [e["scores"].get(key, {}) for e in events.values()]
    losses = [s["nmse"] for s in scores if s.get("nmse") is not None]
    mean = fmean(losses) if scores and len(losses) == len(scores) else None
    return (
        len(losses),
        len(scores),
        mean,
        sum(s.get("joint_pass") is True for s in scores),
    )


def _feature_name(name: str) -> str:
    return {
        "excursion": "peak-to-trough range",
        "turn_count": "number and order of peaks and valleys",
        "turn_timing": "peak and valley times",
        "turn_magnitude": "peak and valley levels",
        "terminal_level": "final temperature",
        "late_change": "late temperature change",
        "quiet_level": "level on a quiet event",
        "stable_tail": "level and variation over a stable tail",
    }.get(name, name.replace("_", " "))


def _inherited_challenger(decision: dict, events: dict) -> str | None:
    """Describe the alternative with the most repaired confirmation events."""
    ranked = []
    parent = decision["parent"]
    inv = decision["inventory"]
    parent_equation = inv[parent]["equation"]
    policy = decision["policies"]["inherited"]
    for key, row in policy["confirmation"]["comparisons"].items():
        if inv[key]["equation"] == parent_equation:
            continue
        mean = _row(events, key)[2]
        if key != parent and mean is not None and "fixed_events" in row:
            ranked.append((-len(row["fixed_events"]), len(row["lost"]), mean, key))
    return min(ranked)[-1] if ranked else None


def _paired_policies(summary: dict, decision: dict, events: dict) -> str:
    results = summary.get("policies", {})
    if not results:
        return ""
    rows = []
    for name, model in results.items():
        if model["selected"] != decision["policies"][name]["selected"]:
            raise ValueError("Policy summary disagrees with the frozen training choice")
        vals = []
        for stage in ("confirmation", "validation"):
            v = model[stage]
            vals.extend([number(v["mean_nmse"]), f"{v['joint_passes']}/{v['events']}"])
        rows.append([name, model["selected"], *vals, _text(model["qualified"])])
    out = "<h2>Effect of expanding the equation family</h2>" + _table(
        [
            "Family",
            "Frozen forecast",
            "Confirmation NMSE",
            "Joint passes",
            "Validation NMSE",
            "Joint passes",
            "Qualified",
        ],
        rows,
    )
    out += (
        "<p>Both policies have the same structural edit slots and refit rule. "
        "The extended library adds a stock-balance operator. It pairs supplied "
        "auxiliary and feed signals with matching public units. The operator "
        "was supplied by the researchers. The pipeline generates eligible pairs, "
        "fits their gains, and chooses the equation from the training results.</p>"
    )
    inherited = decision["policies"]["inherited"]
    best = _inherited_challenger(decision, events)
    if best:
        row = inherited["confirmation"]["comparisons"][best]
        mean = _row(events, best)[2]
        out += (
            "<p>The inherited-family structural challenger "
            f"<code>{escape(best)}</code> "
            f"restored the requested shape on {len(row['fixed_events'])} confirmation "
            f"events and lost {len(row['lost'])} previously passing checks. "
            f"Its mean confirmation NMSE was {number(mean)}. This descriptive "
            "comparison uses the most repaired events, then the fewest losses, "
            "then the lowest mean error.</p>"
        )
    return out


def _display_ids(decision: dict, stage: str, events: dict) -> dict[str, str]:
    parent, selected = decision["parent"], decision["selected"]
    display = {parent: "Original model"}
    if selected != parent:
        display[selected] = "Selected revision"
    inherited = decision.get("policies", {}).get("inherited")
    if inherited:
        deployed = inherited["selected"]
        if deployed not in display:
            display[deployed] = "Inherited family"
        elif stage == "confirmation":
            best = _inherited_challenger(decision, events)
            if best and best not in display:
                display[best] = "Inherited challenger (training only)"
    elif selected == parent and stage != "validation":
        for candidate in decision["nomination"]["advanced"]:
            if candidate != parent and any(
                candidate in e["scores"] for e in events.values()
            ):
                display[candidate] = "Training alternative"
                break
    return display


def _evidence(root: Path, stage: str, title: str, events: dict, decision: dict) -> str:
    if not events:
        return f"<h2>{escape(title)}</h2><p>No events assessed.</p>"
    models = _display_ids(decision, stage, events)
    features = sorted(
        {
            k
            for e in events.values()
            for m in models
            for k in e["scores"].get(m, {}).get("features", {})
        }
    )
    parts = [f"<h2>{escape(title)}</h2>"]
    cols = ["Criterion", *[f"{label} · {key}" for key, label in models.items()]]
    losses = [_row(events, m) for m in models]
    rows = [
        ["Scored events", *[f"{n}/{total}" for n, total, _, _ in losses]],
        ["Mean whole-event NMSE", *[number(mean) for _, _, mean, _ in losses]],
        [
            "Joint passes / all events",
            *[f"{passed}/{total}" for _, total, _, passed in losses],
        ],
    ]
    for feature in features:
        row = [_feature_name(feature).capitalize()]
        for model in models:
            vals = [
                e["scores"].get(model, {}).get("features", {}).get(feature)
                for e in events.values()
            ]
            n = sum(v is not None for v in vals)
            row.append(f"{sum(v is True for v in vals)}/{n}" if n else "Inapplicable")
        rows.append(row)
    parts.append(_table(cols, rows))
    plot = f"figures/{stage}-temperature.png"
    _plot_events(root / plot, events, models)
    parts.append(
        f'<figure><img src="{plot}" alt="Measured and forecast temperature on '
        f'{escape(title.lower())}"></figure>'
    )
    event_rows, witnesses = [], []
    for eid, event in sorted(events.items()):
        y = event["observed"]
        for model in models:
            s = event["scores"].get(model, {})
            forecast = event["predictions"].get(model)
            w = s.get("witnesses")
            if w:
                turns = []
                for field in ("observed_turns", "predicted_turns"):
                    turns.append(
                        "; ".join(
                            f"{x['kind']} {number(x['time'])}, {number(x['level'])} K"
                            for x in w[field]
                        )
                        or "None"
                    )
                witnesses.append(
                    [
                        eid,
                        model,
                        *turns,
                        number(w["time_tolerance"]),
                        number(w["level_tolerance"]),
                        number(w["terminal_error"]),
                    ]
                )
            failures = [k for k, v in s.get("features", {}).items() if v is False]
            event_rows.append(
                [
                    eid,
                    model,
                    number(max(y) - min(y)),
                    number(max(forecast) - min(forecast)) if forecast else "—",
                    number(s.get("nmse")),
                    (
                        ", ".join(_feature_name(f) for f in failures)
                        or "All applicable passed"
                    )
                    if s.get("nmse") is not None
                    else s.get("error", "Forecast unavailable"),
                ]
            )
    parts.append(
        "<details><summary>Scores and missed features by event</summary>"
        + _table(
            [
                "Event",
                "Model",
                "Observed range (K)",
                "Forecast range (K)",
                "NMSE",
                "Missed criteria",
            ],
            event_rows,
        )
        + "</details>"
    )
    if witnesses:
        parts.append(
            "<details><summary>Peaks, valleys and terminal errors</summary>"
            + _table(
                [
                    "Event",
                    "Model",
                    "Observed turns",
                    "Predicted turns",
                    "Time tolerance",
                    "Level tolerance (K)",
                    "Terminal error (K)",
                ],
                witnesses,
            )
            + "</details>"
        )
    return "".join(parts)


def _text(x) -> str:
    """Display small counts or evidence vectors in a table cell."""
    if isinstance(x, bool):
        return "Yes" if x else "No"
    if isinstance(x, (list, dict, tuple)):
        return str(len(x))
    if isinstance(x, float):
        return number(x)
    return str(x) if x is not None else "—"


def _training_protection(diagnosis: dict, confirmation: dict) -> str:
    rows = [
        [
            r["target"],
            _feature_name(r["feature"]),
            ", ".join(r["failed_events"]),
            r["assessed"],
        ]
        for r in diagnosis["failures"]
    ]
    parts = []
    if rows:
        parts.append(
            "<details><summary>Repeated failures on discovery events</summary>"
            + _table(["Target", "Shape", "Events with a miss", "Assessed"], rows)
            + "</details>"
        )
    comp = confirmation["comparisons"]
    if comp:
        records = []
        for key, data in comp.items():
            lost = ", ".join(
                f"{x['event']} ({_feature_name(x['feature'])})"
                for x in data.get("lost", [])
            )
            records.append(
                [
                    key,
                    _text(data["eligible"]),
                    ", ".join(data.get("fixed_events", [])) or "—",
                    lost or "—",
                    data.get("reason") or _text(data.get("nmse_guard_passed")),
                ]
            )
        parts.append(
            "<h3>Confirmation of repairs</h3>"
            + _table(
                [
                    "Candidate",
                    "Eligible",
                    "Requested feature repaired on",
                    "Previously passing features lost",
                    "NMSE guard or failure",
                ],
                records,
            )
        )
    return "".join(parts)


def render(root: Path) -> Path:
    """Require sealed decisions, forecasts and outcomes before rendering the report."""
    summary = sealed_read(root / "summary.json")
    plan = sealed_read(root / "plan.json")
    decision = sealed_read(root / "decision.json")
    forecasts = sealed_read(root / "forecasts.json")
    for name, receipt in (
        ("plan", plan),
        ("decision", decision),
        ("forecasts", forecasts),
    ):
        if summary[name] != receipt["artifact_sha256"]:
            raise ValueError(f"Summary refers to a different {name}")
    if (
        decision["plan"] != plan["artifact_sha256"]
        or forecasts["decision"] != decision["artifact_sha256"]
    ):
        raise ValueError("Fitted models and forecasts must share the frozen plan")
    if set(forecasts["events"]) != set(summary["validation"]):
        raise ValueError("Validation rosters differ from the sealed forecasts")
    for eid, row in summary["validation"].items():
        prediction = forecasts["events"][eid]
        if any(row[key] != prediction[key] for key in ("time", "predictions")):
            raise ValueError("Scored trajectories differ from the sealed forecasts")
    if summary["test_data_opened"] is not False or any(
        summary[k] != decision[k] for k in ["parent", "selected"]
    ):
        raise ValueError("Summary does not match the frozen validation study")
    selected = decision["selected"]
    qualified = summary["qualification"]["qualified"]
    if type(qualified) is not bool:
        raise ValueError("Qualification must have a boolean verdict")
    diagnosis = decision["diagnosis"]
    advanced = decision["nomination"]["advanced"]
    status = (
        "The selected model met the registered qualification criteria."
        if qualified
        else "The selected model missed the registered qualification criteria."
    )
    stage_data = {
        "discovery": decision["internal"]["discovery"],
        "confirmation": decision["internal"]["confirmation"],
        "validation": summary["validation"],
    }
    if not all(eid.startswith("val_") for eid in stage_data["validation"]):
        raise ValueError("Only development validation events may be reported here")
    if any(
        not all(eid.startswith("train_") for eid in stage_data[stage])
        for stage in ["discovery", "confirmation"]
    ):
        raise ValueError("Training diagnostics must use training events")
    stages = {
        "discovery": "Training discovery events",
        "confirmation": "Training confirmation events",
        "validation": "Frozen validation forecasts",
    }
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Automatic CSTR equation revision</title>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>Automatic CSTR equation revision</h1>",
        f"<p><strong>{escape(status)}</strong> The frozen choice was "
        f"<code>{escape(selected)}</code>. These validation events appeared in earlier "
        "development. The test split stayed closed.</p>",
        "<p>"
        + escape(plan["qualification_rule"])
        + " The public task requests a temperature "
        "balance with feed transport, reaction heat and jacket heat exchange. The "
        "experiment supplies that balance and a grammar for editing reaction heat. "
        "Each validation forecast starts from measured T(0). The task supplies "
        "the reactant concentration and jacket temperature trajectories and the "
        "external feed schedules throughout the forecast.</p>",
        "<nav>"
        + link("plan.json", "Protocol")
        + link("decision.json", "Training decision")
        + link("forecasts.json", "Frozen predictions")
        + link("summary.json", "Validation scores")
        + "</nav>",
        _table(
            ["Event set", "Model", "Mean NMSE", "All applicable shapes passed"],
            [
                [stages[stage], model, number(stats[2]), f"{stats[3]}/{stats[1]}"]
                for stage in ("confirmation", "validation")
                for model in dict.fromkeys([decision["parent"], selected])
                for stats in [_row(stage_data[stage], model)]
            ],
        ),
        _paired_policies(summary, decision, stage_data["confirmation"]),
        "<h2>Decision from training</h2>",
        _table(
            ["Receiving equation", "Recurring discrepancy", "Candidates advanced"],
            [
                [
                    diagnosis.get("target") or "None",
                    _feature_name(diagnosis.get("feature") or "None"),
                    ", ".join(advanced) or "None",
                ]
            ],
        ),
    ]
    deploy = decision["deployment"]
    if deploy["confirmed"] != selected:
        parts.append(
            f"<p>The independent training confirmation selected "
            f"<code>{escape(deploy['confirmed'])}</code>. Its all-training "
            "refit failed the feature guard and the parent was deployed.</p>"
        )
    if selected != decision["parent"]:
        parts.append(
            "<p>The revision was selected before validation forecasts "
            "were generated.</p>"
        )
    else:
        parts.append(
            "<p>The pipeline retained the original model. Any alternative shown on "
            "training curves is labeled separately.</p>"
        )
    parts.append(
        "<p>Each event is checked for temperature range, prominent peaks and "
        "valleys, their order, levels and timing, terminal level, and late change. "
        "Quiet events and stable tails are assessed when the observations support "
        "them. A flat measured interval alone cannot establish a dynamical "
        "equilibrium. An unmatched observed peak or valley fails its timing and "
        "level checks as well.</p>"
    )
    parts.append(
        "<details><summary>Thresholds for measured features</summary>"
        + _table(
            ["Engineering tolerance", "Fraction"],
            [
                [_feature_name(k), number(v)]
                for k, v in plan["features"].items()
                if isinstance(v, float)
            ],
        )
        + "</details>"
    )
    parts.append(_training_protection(diagnosis, decision["confirmation"]))
    ranking = decision["nomination"]["ranking"]
    if ranking:
        parts.append(
            "<details><summary>Candidate screening on whole events</summary>"
            + _table(
                [
                    "Candidate",
                    "Eligible",
                    "Restored",
                    "Lost",
                    "Joint passes",
                    "Mean NMSE",
                ],
                [
                    [
                        r["id"],
                        *[
                            _text(r.get(k))
                            for k in (
                                "eligible",
                                "restored",
                                "lost",
                                "joint_passes",
                                "mean_nmse",
                            )
                        ],
                    ]
                    for r in ranking
                ],
            )
            + "</details>"
        )
    fit_rows = {}
    for receipt in decision["fit_receipts"]:
        key = receipt["stage"], receipt["n_events"]
        counts = fit_rows.setdefault(key, [0, 0, 0])
        counts[0] += 1
        counts[1] += int(receipt["valid"])
        counts[2] += sum(int(row.get("nfev", 0)) for row in receipt["optimizer_stages"])
    budget = plan["budget"]
    parts.append(
        "<details><summary>Fitting budget and actual use</summary><p>"
        + escape(plan["allocation"])
        + "</p>"
        + _table(
            [
                "Stage",
                "Training events per fit",
                "Fits",
                "Valid fits",
                "Optimizer-reported function evaluations",
            ],
            [[stage, n, *counts] for (stage, n), counts in fit_rows.items()],
        )
        + f"<p>The allocator reserved {budget['equation_edits']} equation-edit slots. "
        "Totals count optimizer evaluations. Linear fits for starting values "
        "and numerical Jacobian evaluations can add work.</p></details>"
    )
    parts.append("<h3>Equation hypotheses</h3>")
    extra = [
        m
        for p in decision.get("policies", {}).values()
        for m in p["nomination"]["advanced"]
    ]
    for model in dict.fromkeys([decision["parent"], *advanced, *extra, selected]):
        inv = decision["inventory"].get(model, {})
        hypothesis = escape(inv.get("hypothesis", ""))
        equation = escape(inv.get("equation", "See training receipt for equation."))
        parts.append(
            f"<p><strong>{escape(model)}</strong> {hypothesis}</p><pre>{equation}</pre>"
        )
        model_fit = decision["models"].get(model, {})
        coeffs = model_fit.get("best", {})
        if coeffs:
            parts.append(
                "<p>The final fit gave "
                + ", ".join(
                    f"<code>{escape(k)}</code> = {number(v)}"
                    for k, v in coeffs.items()
                    if isinstance(v, (float, int))
                )
                + ".</p>"
            )
        if model_fit.get("law") == "stock_balance":
            parts.append(
                "<p>Reactor measurements supply C(t), and the feed supplies "
                "Cf(t). The registered stock-balance hypothesis links net consumption "
                "to heat release. T = Z - kC gives the temperature at each time. "
                "Its initial Z follows from the two measured initial values. The "
                "algorithm selected and fitted this supplied hypothesis.</p>"
            )
    for stage in ("validation", "discovery", "confirmation"):
        parts.append(_evidence(root, stage, stages[stage], stage_data[stage], decision))
    parts.append("</body></html>")
    path = root / "REPORT.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    print(render(parser.parse_args().output))


if __name__ == "__main__":
    main()
