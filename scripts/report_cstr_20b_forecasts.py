"""Render saved whole-event forecasts for the five public CSTR-easy proposals."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path
from statistics import fmean

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.audit_public_cstr_discovery import format_equation
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table

DEFAULT = Path(__file__).resolve().parents[1] / "output/cstr-20b-forecast-fits-v1"
SHORT = {
    "linear_positive": "Linear, positive heat",
    "linear_signed": "Linear, signed heat",
    "arrhenius_positive": "Arrhenius, positive heat",
    "arrhenius_negative": "Arrhenius, negative heat",
    "initial_arrhenius_positive": "Initial inputs only",
    "algorithm_levels": "Algorithm, signal levels",
    "algorithm_balance": "Algorithm, reactant balance",
}
COLORS = ("#246697", "#a03e69", "#058474", "#be6814", "#74569b", "#517e36", "#277e88")
STYLES = ("--", ":", "-.", (0, (5, 2, 1, 2)), (0, (2, 2)), ":", "--")


def _validate(arms: dict, panel: dict) -> None:
    """Require one scored forecast or one explicit failure per arm and event."""
    if not panel:
        raise ValueError("Expected at least one event")
    for event, row in panel.items():
        time = np.asarray(row["time"], dtype=float)
        y = np.asarray(row["observed"], dtype=float)
        if (
            time.ndim != 1
            or len(time) < 2
            or time.shape != y.shape
            or not np.isfinite(time).all()
            or not (np.diff(time) > 0).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"Invalid observed series for {event}")
        pred, scores = row["predictions"], row["scores"]
        if set(arms) != set(scores) or set(pred) != {
            k for k, s in scores.items() if "error" not in s
        }:
            raise ValueError(f"Forecast roster differs for {event}")
        for name, curve in pred.items():
            values = np.asarray(curve, dtype=float)
            if values.shape != y.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid forecast for {event} / {name}")
            rmse = np.sqrt(np.mean((values - y) ** 2))
            if "rmse_K" in scores[name] and not np.isclose(
                rmse, scores[name]["rmse_K"], rtol=1e-6, atol=1e-10
            ):
                raise ValueError(f"Forecast RMSE differs from scored curve for {event}")


def _identical_display(panel: dict, names: list[str]) -> list[list[str]]:
    """Merge traces closer than 0.0001 K at all times on all displayed events."""
    groups: list[list[str]] = []
    for name in names:
        for group in groups:
            first = group[0]
            if all(
                name in row["predictions"]
                and first in row["predictions"]
                and np.allclose(
                    row["predictions"][name],
                    row["predictions"][first],
                    atol=1e-4,
                    rtol=0,
                )
                for row in panel.values()
            ):
                group.append(name)
                break
        else:
            groups.append([name])
    return groups


def _draw_observed(ax, row: dict):
    ax.grid(alpha=0.17)
    ax.spines[["top", "right"]].set_visible(False)
    ax.ticklabel_format(useOffset=False, axis="y")
    return ax.plot(
        row["time"], row["observed"], color="#182b39", lw=2.6, label="Observed"
    )[0]


def _proposal_figure(path: Path, arms: dict, panel: dict) -> list[list[str]]:
    """Focus the shared event axes on the measured temperature excursion."""
    names = [k for k, a in arms.items() if a["kind"] == "proposal"]
    groups = _identical_display(panel, names)
    cols = min(2, len(panel))
    rows = math.ceil(len(panel) / cols)
    fig = Figure(figsize=(6.05 * cols, 3.2 * rows + 0.5), constrained_layout=True)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    handles = {}
    for ax, (eid, row) in zip(axes, sorted(panel.items()), strict=False):
        handles["Observed"] = _draw_observed(ax, row)
        for i, group in enumerate(groups):
            key = group[0]
            if key in row["predictions"]:
                label = " / ".join(SHORT.get(k, arms[k]["label"]) for k in group)
                if set(group) == {
                    "linear_positive",
                    "linear_signed",
                    "arrhenius_positive",
                }:
                    label = "Linear (positive or free h) / positive Arrhenius"
                handles[label] = ax.plot(
                    row["time"],
                    row["predictions"][key],
                    color=COLORS[i % len(COLORS)],
                    ls=STYLES[i % len(STYLES)],
                    lw=1.85,
                )[0]
        low, high = min(row["observed"]), max(row["observed"])
        span = max(high - low, 1.0)
        model_values = [row["predictions"][k] for k in names if k in row["predictions"]]
        ymin = max(min([low, *(min(c) for c in model_values)]), low - span)
        ymax = min(max([high, *(max(c) for c in model_values)]), high + span)
        pad = 0.09 * (ymax - ymin) if ymax > ymin else 0.5
        ax.set(
            ylim=(ymin - pad, ymax + pad),
            title=eid.replace("val_", "Validation "),
            ylabel="Reactor temperature (K)",
            xlabel="Time (public grid)",
        )
    for ax in axes[len(panel) :]:
        ax.set_visible(False)
    fig.legend(
        handles.values(),
        handles,
        loc="outside upper center",
        ncols=min(2, len(handles)),
        frameon=False,
        fontsize=9,
    )
    fig.savefig(path, dpi=155, facecolor="white")
    return groups


def _full_figure(path: Path, arms: dict, panel: dict) -> None:
    """Show every complete curve at its own range, including extreme excursions."""
    events = sorted(panel.items())
    fig = Figure(
        figsize=(3.05 * len(events) + 1.3, 1.8 * len(arms) + 0.7),
        constrained_layout=True,
    )
    axes = fig.subplots(len(arms), len(events), squeeze=False, sharex="col")
    for i, (key, arm) in enumerate(arms.items()):
        for j, (eid, row) in enumerate(events):
            ax = axes[i, j]
            observed = _draw_observed(ax, row)
            ax.tick_params(labelsize=8)
            if key in row["predictions"]:
                ax.plot(
                    row["time"],
                    row["predictions"][key],
                    color="#007b71",
                    ls="--",
                    lw=1.7,
                )
            else:
                ax.text(
                    0.5,
                    0.82,
                    "Forecast unavailable",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=8,
                )
            if j == 0:
                ax.set_ylabel(SHORT.get(key, arm["label"]).replace(", ", ",\n"), size=9)
            if i == 0:
                ax.set_title(eid.replace("val_", "Validation "))
            if i == len(arms) - 1:
                ax.set_xlabel("Time (public grid)", size=9)
    # Legend uses a detached line even when the last model failed to forecast.
    forecast = axes[0, 0].plot([], [], color="#007b71", ls="--", lw=1.7)[0]
    fig.legend(
        [observed, forecast],
        ["Observed temperature (K)", "Forecast (K)"],
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(path, dpi=135, facecolor="white")


def _metrics(panel: dict, key: str) -> tuple[str, str, str]:
    scores = [r["scores"][key] for r in panel.values()]
    passes = f"{sum(s.get('joint_pass') is True for s in scores)}/{len(scores)}"
    if any("error" in s for s in scores):
        return "—", "—", passes
    mean_nmse = fmean(s["nmse"] for s in scores)
    mean_rmse = fmean(
        float(
            np.sqrt(np.mean((np.asarray(r["predictions"][key]) - r["observed"]) ** 2))
        )
        for r in panel.values()
    )
    return number(mean_nmse), number(mean_rmse), passes


def _equation(arm: dict) -> str:
    """Display archived generator supports in ordinary mathematical notation."""
    if arm["kind"] != "algorithm" or not arm.get("parameters"):
        return arm["equation"]
    terms = []
    for key, weight in arm["parameters"].items():
        kind, _, tail = key.partition("(")
        if kind not in {"contrast", "level", "increment", "constant"}:
            return arm["equation"]
        channels = tail.removesuffix(")").split(",") if tail != ")" else []
        terms.append({"kind": kind, "channels": channels, "coefficient": weight})
    return format_equation(terms)


def render(
    root: Path, arms: dict, panels: dict, *, metadata: dict | None = None
) -> Path:
    """Generate a standalone report using saved forecasts and scores."""
    if not arms or "validation" not in panels:
        raise ValueError("Expected fitted arms and a validation panel")
    arms = {k: arms[k] for k in [*SHORT, *sorted(set(arms) - set(SHORT))] if k in arms}
    for panel in panels.values():
        _validate(arms, panel)
    figdir = root / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    val = panels["validation"]
    groups = _proposal_figure(figdir / "validation-trajectories.png", arms, val)
    _full_figure(figdir / "validation-full-range.png", arms, val)
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>CSTR-easy forecasts from GPT-OSS-20B</title><style>{STYLE}</style>",
        "<h1>CSTR-easy forecasts from GPT-OSS-20B</h1>",
        "<p>Each forecast starts at the event's first measured reactor temperature. "
        "The fitted equation then uses its own temperature and the supplied signals. "
        "Shared coefficients were estimated on whole training events.</p>",
        "<h2>Development validation</h2>",
        '<figure><a href="figures/validation-trajectories.png">'
        '<img src="figures/validation-trajectories.png" '
        'alt="Observed and predicted reactor temperatures on each validation event">'
        "</a><figcaption>The vertical axes include measured temperatures and nearby "
        "forecasts. The full-range figure below also displays any distant excursions."
        "</figcaption></figure>",
    ]
    for group in groups:
        if len(group) > 1:
            names = ", ".join(escape(arms[k]["label"]) for k in group)
            parts.append(
                f"<p>Overlapping forecasts ({names}) share a line. "
                "Their largest pointwise difference is below 0.0001 K.</p>"
            )
    parts.append(
        "<h2>Forecast accuracy</h2><p>Each event receives equal weight. "
        "NMSE divides time-averaged squared temperature error by the fitting "
        "data's temperature variance. RMSE is computed in kelvin for each "
        "event and then averaged. The pass count requires every applicable "
        "shape check to pass on that event.</p>"
    )
    if metadata and "fit_events" in metadata and "confirmation" in panels:
        n = int(metadata["fit_events"])
        m = len(panels["confirmation"])
        parts.append(
            f"<p>Confirmation used coefficients fitted on {n - m} training events and "
            f"scored the other {m} events. Validation used coefficients refitted on "
            f"all {n} training events. Every submitted interpretation is shown.</p>"
        )
    display_splits = [k for k in ("confirmation", "validation") if k in panels]
    headers = ["Family or interpretation", "Seeds"]
    for split in display_splits:
        headers += [
            f"{split.title()} NMSE",
            f"RMSE (K), {split}",
            f"Shape passes, {split}",
        ]
    rows = []
    for key, arm in arms.items():
        seed_names = ", ".join(map(str, arm.get("seeds", [])))
        row = [arm["label"], seed_names or "Algorithm"]
        for split in display_splits:
            row.extend(_metrics(panels[split], key))
        rows.append(row)
    parts.append(_table(headers, rows))
    parts.append(
        "<h2>Full temperature range</h2>"
        '<figure><a href="figures/validation-full-range.png">'
        '<img src="figures/validation-full-range.png" '
        'alt="Observed temperature and every full-range forecast">'
        "</a><figcaption>Each row shows a fitted equation. Each column shows "
        "one development event. Vertical scales include the entire observed "
        "and predicted temperature range for that model and event. "
        "The last rows show the algorithm-generated comparisons.</figcaption></figure>"
    )
    parts.append("<details><summary>Validation NMSE by event</summary>")
    parts.append(
        _table(
            ["Family or interpretation", *sorted(val)],
            [
                [
                    a["label"],
                    *(number(val[e]["scores"][k].get("nmse")) for e in sorted(val)),
                ]
                for k, a in arms.items()
            ],
        )
    )
    parts.append("</details><h2>Equations and fitted coefficients</h2>")
    for arm in arms.values():
        parts.append(
            f"<h3>{escape(arm['label'])}</h3><pre>{escape(_equation(arm))}</pre>"
        )
        if arm.get("interpretation"):
            parts.append("<p>" + escape(arm["interpretation"]) + "</p>")
        if arm.get("parameters"):
            params = json.dumps(arm["parameters"], ensure_ascii=False, indent=2)
            parts.append(
                "<details><summary>Fitted coefficients</summary><pre>"
                + escape(params)
                + "</pre></details>"
            )
    parts.append(
        "<h2>What the algorithm could search</h2>"
        "<p>The earlier hand-built option combined reactant transport and "
        "accumulation in a single candidate. The from-scratch algorithm "
        "could choose a difference between any two signals with matching "
        "units and an increment of any supplied signal as independent "
        "terms. It chose both for reaction heat.</p>"
        "<pre>q = c (Cf &minus; C) &minus; k dC/dt\n"
        "dT/dt = a (Tf &minus; T) + b (Tj &minus; T) + q</pre>"
        "<p>The five 20B requests supplied the public task and 112 "
        "synchronized training measurements. Each seed wrote its own "
        "equations. The numerical constructor used every fitting interval. "
        "The results here concern CSTR-easy, which supplies concentration "
        "and jacket temperature throughout each forecast.</p>"
    )
    if metadata and metadata.get("report_note"):
        parts.append(f"<p>{escape(metadata['report_note'])}</p>")
    files = (
        ("plan.json", "Fit plan"),
        ("frozen.json", "Frozen fits"),
        ("forecasts.json", "Forecasts"),
        ("evaluation.json", "Event scores"),
        ("summary.json", "Summary"),
        ("audit.json", "Independent integration audit"),
        ("shared-initial-bound.json", "Initial-slope error bound"),
        ("../cstr-public-proposals-20b-v1/REPORT.html", "Original 20B equations"),
        ("../cstr-public-discovery-final/REPORT.html", "Algorithmic construction"),
    )
    parts.append(
        "<footer>"
        + " ".join(link(p, s) for p, s in files if (root / p).is_file())
        + "</footer></html>"
    )
    path = root / "REPORT.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def render_frozen(root: Path) -> Path:
    """Read and verify sealed evaluation and summary files."""
    evaluation = sealed_read(root / "evaluation.json")
    summary = sealed_read(root / "summary.json")
    if (
        "evaluation" in summary
        and summary["evaluation"] != evaluation["artifact_sha256"]
    ):
        raise ValueError("Summary and evaluation receipts differ")
    return render(
        root, summary["arms"], evaluation["panels"], metadata=summary.get("metadata")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(render_frozen(parser.parse_args().root))


if __name__ == "__main__":
    main()
