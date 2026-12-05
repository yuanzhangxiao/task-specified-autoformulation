"""Render the training-only comparison of witness-nominated nonlinear equations."""

from __future__ import annotations

from fractions import Fraction
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.plot_minimum_cost_repairs import render as plot_forecasts
from scripts.report_automatic_memory import _equation
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_memory_shape_shortlist import _panel_score
from scripts.report_quiet_turn_memory import _quiet, _selection_witnesses, _turns
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_turn_constrained_memory import prior


def _equation_text(model: dict) -> str:
    """Format the recorded physical equation and its initialization."""
    lines = _equation(model).splitlines()
    quadratic = model.get("quadratic")
    if quadratic:
        (left, right), (a, b) = quadratic["inputs"], quadratic["centers"]
        term = f"({left} - ({a:.7g}))"
        term += "²" if left == right and a == b else f" ({right} - ({b:.7g}))"
        k = quadratic["coefficient"]
        op = "+" if k >= 0 else "-"
        lines[0] += f" {op} {abs(k):.7g} {term}"
    return "\n".join(lines)


def _forecast_panels(
    data: dict, events: list[str], target: str, models: dict[str, dict]
) -> list[dict]:
    """Reproduce each displayed forecast using only its initial target reading."""
    from scripts.run_witness_nonlinear import predict

    frames = []
    for event in events:
        if not event.startswith("train_"):
            raise ValueError("The report requires public training events")
        row = data[event]
        target_values = np.asarray(row["targets"][target], dtype=float)
        estimates = {
            label: np.asarray(
                predict(model, row, target),
                dtype=float,
            )
            for label, model in models.items()
        }
        frames.append(
            {
                "id": event,
                "time": row["time"],
                "observed": target_values,
                "predictions": estimates,
            }
        )
    return frames


def _witness_figure(path: Path, frames: list[dict], witness: dict, unit: str) -> str:
    """Plot weighted measured and fitted trajectories for one affine witness."""
    if not frames or not witness:
        return ""
    by_event = {row["id"]: row for row in frames}
    weights = {k: float(Fraction(v)) for k, v in witness["weights"].items()}
    time = np.asarray(by_event[next(iter(weights))]["time"])
    if any(not np.array_equal(by_event[k]["time"], time) for k in weights):
        raise ValueError("The witness needs a common complete time grid")
    reference = next(iter(by_event.values()))
    predicted = {
        label: sum(w * by_event[k]["predictions"][label] for k, w in weights.items())
        for label in reference["predictions"]
    }
    observed = sum(w * by_event[k]["observed"] for k, w in weights.items())
    idx = witness["index"]
    fig = Figure(figsize=(10.5, 3.6), dpi=140, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.axhline(0, color="#aaa", lw=0.8)
    ax.axvline(time[idx], color="#aaa", lw=1, ls=":")
    ax.plot(time, observed, color="#282828", lw=2.4, label="Observed")
    # Match each equation's style in the whole-event panels below.
    colors = ("#126b83", "#a33f51", "#427939", "#7262a4", "#3064a4")
    styles = ("-", "--", "-.", ":")
    scores = []
    for i, (label, y) in enumerate(predicted.items()):
        ax.plot(
            time,
            y,
            label=label,
            color=colors[i % len(colors)],
            ls=styles[i % len(styles)],
            lw=1.6,
        )
        scores.append([label, number(y[idx]), number(y[idx] - observed[idx])])
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Weighted target difference ({unit})")
    ax.legend(
        frameon=False, loc="upper left", bbox_to_anchor=(0, 1.30), ncols=3, fontsize=9
    )
    fig.savefig(path)
    labels = ", ".join(f"{event} ({w:+.5g})" for event, w in weights.items())
    return (
        "<h3>Did the fitted coefficient explain the difference?</h3>"
        f"<p>The measured weighted difference at time {number(time[idx])} "
        f"is <strong>{number(observed[idx])} {escape(unit)}</strong>. "
        f"The training events and weights are {escape(labels)}. "
        "The same weights cancel the original supplied histories. They imply a "
        "zero weighted forecast for a shared affine ODE under the registered "
        "initialization.</p>"
        + _table(
            [
                "Fitted equation",
                f"Predicted ({unit})",
                f"Predicted - observed ({unit})",
            ],
            scores,
        )
        + f"<figure><img src='{path.name}' alt='Measured and predicted signed "
        "superposition difference over time'><figcaption>The dotted vertical line "
        "marks the fitting sample used to nominate terms. Curves share the same "
        "weights at every sample.</figcaption></figure>"
    )


def _figure(root: Path, stem: str, frames: list, target: str, unit: str) -> str:
    """Plot paired rollouts and prediction errors in the original target units."""
    if not frames or not frames[0]["predictions"]:
        return ""
    path = root / f"{stem}-forecasts.png"
    plot_forecasts(path, frames, target, unit)
    return (
        f"<figure><img src='{path.name}' alt='Measured and simulated {escape(target)} "
        "and signed errors by training event'><figcaption>The lower panel shows "
        f"forecast minus observation in {escape(unit)}.</figcaption></figure>"
    )


def _term_name(term: dict | None) -> str:
    """Label a single centered input product by its public channel names."""
    if not term:
        return "None"
    left, right = term["inputs"]
    return f"{left}²" if left == right else f"{left} · {right}"


def _nomination(nomination: dict) -> str:
    """Explain which input histories can generate the weighted output discrepancy."""
    rows = []
    for candidate in nomination["candidates"]:
        term = candidate["term"]
        evidence = candidate["evidence"]
        intervals = [
            f"{number(pair[0])} to {number(pair[1])}"
            if (pair := item["first_active_interval"]) is not None
            else "—"
            for item in evidence
        ]
        rows.append(
            [
                _term_name(term),
                "Yes" if candidate["nominated"] else "No",
                candidate["fitting_events_with_varying_feature"],
                ", ".join(intervals) or "—",
            ]
        )
    return (
        "<h3>Which products could change the weighted forecast?</h3>"
        "<p>Each candidate adds one product of two centered supplied signals to "
        "the target derivative. A repeated signal gives a square. For every "
        "witness, the screen checks the weighted product throughout the intervals "
        "before the discrepancy. The nominal coefficient remains to be fitted.</p>"
        + _table(
            [
                "Added term",
                "Nominated",
                "Fitting events with varying term",
                "First differing interval per witness",
            ],
            rows,
        )
        + f"<p>The primary policy nominated "
        f"<strong>{escape(_term_name(nomination['selected']))}</strong>. It prefers "
        "fewer distinct input arguments and then more fitting events with a "
        "varying term. Input names break any remaining ties.</p>"
        + f"<p>The weighted histories have rank "
        f"{nomination['witness_signature_rank']} on these witnesses. Proportional "
        "histories can generate the same weighted forcing after rescaling the "
        "coefficient. Whole-event forecasts also use information outside this "
        "comparison.</p>"
    )


POLICY_LABELS = {
    "scalar": "Scalar",
    "memory": "Affine memory",
    "ranked": "Nominated term",
    "breadth": "All nominated terms",
    "audit": "Exhaustive comparison",
}


def _model_name(model: dict) -> str:
    q = model.get("quadratic")
    base = "Memory" if model.get("kind") == "lag" else "Scalar"
    return base + (" + " + _term_name(q) if q else "")


def _panel_text(value: dict | None) -> str:
    return _panel_score({"score": value}, "score")


def _result(folds: dict, groups: dict) -> str:
    """State what the protected selector returned and compare paired forecasts."""
    examples = []
    counts = {"ranked": 0, "breadth": 0}
    for key, fold in folds.items():
        for policy in counts:
            decision = fold["policies"][policy]
            row = fold["rows"].get(decision["selected"])
            if row and row["model"].get("quadratic"):
                counts[policy] += 1
                examples.append((key, fold, policy, row))
    if not folds:
        return "<p>No training rotation produced a comparison.</p>"
    reached = sum(
        bool(groups[f["group"]]["nomination"]["nominated"]) for f in folds.values()
    )
    outcome = (
        f"The fitting data nominated a quadratic term on {reached} of "
        f"{len(folds)} rotations. Spending the full memory budget on the first "
        f"nominated term returned a quadratic forecast on <strong>{counts['ranked']}"
        f"</strong>. Spreading the same budget across all nominated terms "
        f"returned one on <strong>{counts['breadth']}</strong>."
    )
    if reached < len(folds):
        outcome += (
            " When fitting yields no nomination, both nonlinear search policies "
            "use exactly the same candidates as the affine memory control."
        )
    if examples:
        name, fold, _, row = examples[0]
        memory = fold["policies"]["memory"]["confirmation"] or {}
        parent = fold["rows"]["parent"]["confirmation"]
        outcome += (
            f" On {escape(name)}, confirmation NMSE was "
            f"{number(row['confirmation'].get('mean_nmse'))} for the selected "
            f"{escape(_term_name(row['model']['quadratic']))} equation, "
            f"{number(memory.get('mean_nmse'))} for the memory policy and "
            f"{number(parent.get('mean_nmse'))} for the scalar parent."
        )
        if row["witness"]:
            w = row["witness"][0]
            outcome += (
                f" The fitted nonlinear equation predicted a weighted difference "
                f"of {number(w['predicted'])} against an observed "
                f"{number(w['observed'])}."
            )
    return f"<p>{outcome}</p>"


def _decisions(folds: dict) -> str:
    rows = []
    for key, fold in folds.items():
        for policy, label in POLICY_LABELS.items():
            if policy not in fold["policies"]:
                continue
            p = fold["policies"][policy]
            chosen = fold["rows"].get(p["selected"], {})
            choice = _model_name(chosen["model"]) if chosen else "No return"
            rows.append(
                [
                    key,
                    label,
                    p["cells"],
                    len(p["strict"]),
                    len(p["improvements"]),
                    p["reason"].replace("_", " "),
                    choice,
                    _panel_text(p["confirmation"]),
                ]
            )
    return _table(
        [
            "Rotation",
            "Search",
            "Rate cells",
            "Strict",
            "Protected",
            "Decision",
            "Returned equation",
            "Confirmation NMSE · shape checks",
        ],
        rows,
    )


def _display_models(fold: dict) -> dict:
    """Show the scalar control, fitting examples and any distinct nonlinear choice."""
    labels = {}
    for name, key in fold["display"].items():
        if key and key in fold["rows"]:
            labels.setdefault(key, name)
    selected = fold["policies"]["ranked"]["selected"]
    if selected and fold["rows"][selected]["model"].get("quadratic"):
        labels[selected] = "Selected nonlinear"
    # Distinguish a scalar fallback from a new equation in the graph legends.
    if "parent" in labels:
        labels = {
            "parent": "Scalar parent",
            **{k: v for k, v in labels.items() if k != "parent"},
        }
    return {label: fold["rows"][key] for key, label in labels.items()}


def _group(name: str, group: dict) -> str:
    entries = []
    for family in group["families"].values():
        counts = ", ".join(f"{k} {v}" for k, v in family["statuses"].items())
        entries.append(
            [
                family["driver"] or "Scalar",
                _term_name(family["term"]),
                family["grid_cells"],
                family["solver_calls"],
                family["verified"],
                family["advanced"],
                counts,
            ]
        )
    content = [
        f"<h2>Fitting group {escape(name)}</h2>",
        f"<p>Events {escape(', '.join(group['events']))}.</p>",
        _nomination(group["nomination"]),
        "<h3>Fitting effort per equation family</h3>",
        _table(
            [
                "Memory driver",
                "Added term",
                "Registered rate cells",
                "Solver calls",
                "Verified fits",
                "Survived fitting checks",
                "Numerical outcomes",
            ],
            entries,
        ),
    ]
    return "".join(content)


def _family_examples(fold: dict, group: dict) -> str:
    """Show the shape and witness tradeoffs of each family's fitting-only choice."""
    rows = []
    for key, result in fold["family_results"].items():
        example = fold["rows"].get(result["diagnostic"])
        if example is None:
            continue
        decision = result["decision"]
        model = example["model"]
        witness_values = ", ".join(number(w["predicted"]) for w in example["witness"])
        rows.append(
            [
                group["families"][key]["driver"] or "Scalar",
                _term_name(model.get("quadratic")),
                _panel_score(example, "fitting"),
                _panel_score(example, "selection"),
                _panel_score(example, "confirmation"),
                witness_values or "—",
                len(decision["improvements"]),
            ]
        )
    if not rows:
        return ""
    return (
        "<details><summary>Fitting examples from each equation family</summary>"
        "<p>The example for each family was chosen on fitting events. The last "
        "column counts fits in that family's full grid that met the "
        "protected-improvement rule on fitting and selection events.</p>"
        + _table(
            [
                "Memory driver",
                "Added term",
                "Fitting NMSE · shapes",
                "Selection NMSE · shapes",
                "Confirmation NMSE · shapes",
                "Predicted weighted difference",
                "Protected improvements",
            ],
            rows,
        )
        + "</details>"
    )


def _forecast_sections(
    root: Path, name: str, fold: dict, group: dict, data: dict, target: str, unit: str
) -> str:
    models = _display_models(fold)
    if not models:
        return "<p>This rotation returned no scored models.</p>"
    sections = [
        _table(
            ["Equation", "Product coefficient", "Fitting", "Selection", "Confirmation"],
            [
                [label, number(row["model"].get("quadratic", {}).get("coefficient"))]
                + [
                    _panel_score(row, p)
                    for p in ("fitting", "selection", "confirmation")
                ]
                for label, row in models.items()
            ],
        ),
        "<p>Each panel shows mean whole-event NMSE and passed/applicable shape "
        "checks. The product coefficient is shared across all events.</p>",
        _family_examples(fold, group),
    ]
    f = group["events"]
    scale = float(np.std(np.concatenate([data[k]["targets"][target] for k in f])))
    for panel in ("fitting", "selection", "confirmation"):
        events = fold["events"][panel]
        ready = {
            label: row["model"]
            for label, row in models.items()
            if all(
                "nmse" in (row.get(panel) or {}).get("events", {}).get(k, {})
                for k in events
            )
        }
        if not ready:
            continue
        frames = _forecast_panels(data, events, target, ready)
        if panel == "fitting":
            witnesses = group["nomination"]["witnesses"]
            for i, witness in enumerate(witnesses):
                sections.append(
                    _witness_figure(
                        root / f"{name}-witness-{i}.png", frames, witness, unit
                    )
                )
            sections.append(
                "<details><summary>Protected quiet levels and turns</summary>"
            )
            for q in group["quiet"]:
                sections.append(
                    _quiet(
                        [v for v in frames if v["id"] == q["event"]],
                        q["tolerance"],
                        unit,
                    )
                )
            sections.append(_turns(group["turns"], frames, unit))
            sections.append("</details>")
        sections.append(f"<h3>{panel.capitalize()} events</h3>")
        sections.append(_figure(root, name + "-" + panel, frames, target, unit))
        if panel == "selection":
            sections.append(_selection_witnesses(frames, scale, unit))
    sections.append("<h3>Fitted equations</h3>")
    for label, row in models.items():
        sections.append(
            f"<p><strong>{escape(label)}</strong></p>"
            f"<pre>{escape(_equation_text(row['model']))}</pre>"
        )
    return "".join(sections)


def _contrast_audit(root: Path, summary: dict) -> str:
    """Report a separately sealed fitting-only proof for this experiment."""
    path = root / "contrast-audit.json"
    if not path.exists():
        return ""
    audit = sealed_read(path)
    group = audit["group"]
    if (
        audit["protocol"] != "witness-contrast-curve-audit-1"
        or audit["post_hoc"] is not True
        or group not in summary["groups"]
        or audit["target"] != summary["target"]
        or audit["plan"] != summary["plan"]
        or sealed_read(root / "plan.json")["artifact_sha256"] != audit["plan"]
    ):
        raise ValueError("Contrast audit belongs to a different experiment")
    fitting = sealed_read(root / group / "fitting.json")
    if (
        fitting["artifact_sha256"] != audit["fitting_receipt"]
        or fitting["plan"] != audit["plan"]
        or fitting["group"] != summary["groups"][group]
        or audit["fitting_events"] != fitting["group"]["events"]
    ):
        raise ValueError("Contrast audit belongs to a different fitting group")
    unit = escape(summary["unit"])
    sections = [
        "<h2>Can the equations reproduce the sign reversal?</h2>"
        f"<p>This follow-up uses fitting group {escape(group)}. The forecast choices "
        "above were sealed before this check.</p>"
    ]
    for w in audit["witnesses"]:
        floor = w["all_terms_any_rate_per_observation_floor"]
        if floor is None or floor <= 0:
            continue
        events = ", ".join(sorted(w["weights"]))
        extremes = sorted(w["contrast_extrema"], key=lambda point: point["time"])
        measurements = " and ".join(
            f"{point['observed']:+.5g} {unit} at time {number(point['time'])}"
            for point in extremes
        )
        sections.append(
            f"<p>The weighted {escape(summary['target'])} difference across "
            f"{escape(events)} was {measurements}.</p>"
            "<p>The affine terms and memory cancel for these event weights. The "
            "remaining weighted squares and products are all proportional to one "
            "input curve with a fixed sign. Any constant-coefficient sum of them "
            "therefore has a fixed sign, and the scalar equation integrates that "
            "forcing from a zero initial difference with a positive exponential "
            "weight. Its predicted difference cannot cross from positive to "
            "negative for any feedback or memory decay rate.</p>"
            f"<p>At least one individual forecast must miss its observation by "
            f"<strong>{number(floor)} {unit}</strong> or more. This rules out "
            "exact reproduction within these equation families. Adequacy under "
            "the registered error tolerances is assessed by the forecast scores "
            "above.</p>"
        )
    if len(sections) == 1:
        sections.append(
            "<p>This group yielded no positive error bound for the full family.</p>"
        )
    sections.append("<p><a href='contrast-audit.json'>Sealed contrast audit</a></p>")
    return "".join(sections)


def render(root: Path, public: Path, summary: dict) -> None:
    """Render a development report from sealed choices using public training events."""
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Choosing a nonlinear equation from training evidence</title>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>Can the training trajectories choose a nonlinear term?</h1>",
        f"<p>Public task <code>{escape(summary['task'])}</code></p>",
    ]
    if summary["status"] == "complete":
        folds = summary["folds"]
        html.extend(
            [
                "<h2>Forecast decisions</h2>",
                _result(folds, summary["groups"]),
                "<p>The nomination and fitting stages use the fitting events. Each "
                "rotation uses whole training events to choose a forecast and separate "
                "training events to score that choice. Rotations reuse observations, "
                "so they measure sensitivity to the split given the previously "
                "studied equation structure. Official validation and "
                "test data remain unopened. The tables show the rate cells "
                "available to each family and the total considered by each policy. "
                "On every rotation the scalar parent is available as a fallback. "
                "Affine memory, one nominated term and all nominated terms "
                "each get the same number of memory rate cells. The exhaustive "
                "comparison uses the full grid for every family.</p>",
                _decisions(folds),
                _contrast_audit(root, summary),
            ]
        )
        for name, group in summary["groups"].items():
            html.append(_group(name, group))
        data = prior.fixed.pilot.load_rows(public, "train")
        for index, (name, fold) in enumerate(folds.items()):
            if index:
                html.append(f"<details><summary>Rotation {escape(name)}</summary>")
            html.append(f"<h2>Rotation {escape(name)}</h2>")
            role = fold["events"]
            html.append(
                f"<p>Selection uses {escape(', '.join(role['selection']))}. "
                f"Confirmation uses {escape(', '.join(role['confirmation']))}.</p>"
            )
            html.append(
                _forecast_sections(
                    root,
                    name,
                    fold,
                    summary["groups"][fold["group"]],
                    data,
                    summary["target"],
                    summary["unit"],
                )
            )
            if index:
                html.append("</details>")
    else:
        html.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    (root / "REPORT.html").write_text(
        "".join(html) + "</body></html>", encoding="utf-8"
    )
