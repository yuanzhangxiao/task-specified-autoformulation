"""Render the synthetic accuracy-constrained fitting comparison from sealed receipts."""

# ruff: noqa: E501 -- HTML paragraphs and style declarations are written as prose.
from __future__ import annotations

import argparse
from html import escape
from os.path import relpath
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_hidden_form_forecasts import _table

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "output/accuracy-constrained-stopping-20261129"
DOC = PROJECT / "docs/PHASE_C_ACCURACY_CONSTRAINED_STOPPING.md"

STYLE = """
:root{background:#fffdfa;color:#1f3338;font:17px/1.55 system-ui,sans-serif}
body{max-width:73rem;margin:auto;padding:2rem 1.4rem 4rem}h1,h2{font-family:Georgia,serif;line-height:1.16;color:#193e42}
h1{font-size:clamp(2rem,4vw,3.2rem)}h2{font-size:1.65rem}
figure{margin:1.25rem 0}figure img{width:100%;height:auto}figcaption{font-size:.9rem;max-width:88ch}section{border-top:1px solid #9caea6;padding-top:.55rem;margin-top:1.6rem}p{max-width:87ch}
a{color:#16646b}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.88rem}
td,th{text-align:right;padding:.48rem .6rem;border-bottom:1px solid #ced6d2;font-variant-numeric:tabular-nums}
th{background:#e7eeeb;white-space:normal}td:first-child,th:first-child{text-align:left}footer{margin-top:1.8rem}
"""


def _policy(name: str, design: dict) -> str:
    if name in design["gain_cutoffs"]:
        return f"Estimated gain ≤ {design['gain_cutoffs'][name]:g}"
    if name == design["reference"]:
        return "Fit every survivor"
    if name == "first_survivor":
        return "Stop after first fit"
    if name in design["comparators"]:
        return f"First selection NMSE ≤ {design['comparators'][name]:g}"
    raise ValueError(f"Unknown policy {name}")


def _value(x: float | None) -> str:
    return "—" if x is None else f"{x:.6f}"


def _percent_saved(used: int, total: int) -> str:
    return f"{1 - used / total:.1%}" if total else "—"


def _limits(
    rows: list[dict], comparison: dict, ref: str, audit: dict, design: dict
) -> str:
    """Show the certified choice for every allowance with its fresh audit outcome."""
    table = []
    for row in rows:
        name = row["selected"]
        selected = audit[name]
        if name == ref:
            upper = lower = 0.0
        else:
            upper = comparison[name]["upper_excess_nmse"]
            lower = comparison[name]["lower_fits_saved"]
        table.append(
            [
                f"{row['margin']:g}",
                _policy(name, design),
                len(row["eligible"]),
                _value(upper),
                _value(lower),
                _value(selected["mean_nmse"]),
                selected["fits"],
                _percent_saved(selected["fits"], audit[ref]["fits"]),
            ]
        )
    return _table(
        [
            "Allowed increase in mean NMSE",
            "Selected",
            "Eligible challengers",
            "Upper bound on excess NMSE",
            "Lower bound on fits saved / task",
            "Audit NMSE",
            "Audit fits",
            "Audit fits saved (%)",
        ],
        table,
    )


def _body(
    design: dict, gate: dict, audit: dict, cells: list[dict], offline: dict
) -> str:
    """Display calibration evidence independently of audit scores."""
    ref = design["reference"]
    confidence = f"{design['confidence']:.0%}"
    selections = gate["selections"]
    if [s["margin"] for s in selections] != design["margins"] or gate[
        "reference"
    ] != ref:
        raise ValueError("Calibration differs from registered margins or reference")
    selected = next(
        row["selected"]
        for row in selections
        if row["margin"] == design["primary_margin"]
    )
    name = escape(_policy(selected, design))
    base, got = audit[ref], audit[selected]
    if any(
        (r["tasks"], r["returned"]) != (base["tasks"], base["returned"])
        for r in audit.values()
    ):
        raise ValueError("Audit population or coverage differs across policies")
    saved = base["fits"] - got["fits"]
    total = base["tasks"]
    primary = (
        f"At the primary accuracy allowance of <strong>{design['primary_margin']:g} NMSE</strong>, "
        f"calibration selected <strong>{name}</strong>. Across {total:,} independent audit tasks, "
        f"it requested <strong>{got['fits']:,} fits</strong> compared with {base['fits']:,} for the reference, "
        f"saving <strong>{saved:,} ({_percent_saved(got['fits'], base['fits'])})</strong>. Both returned models on "
        f"{base['returned']:,} tasks. On these same tasks, mean uncapped forecast NMSE was "
        f"<strong>{_value(got['mean_nmse'])}</strong> for the selected rule and "
        f"<strong>{_value(base['mean_nmse'])}</strong> for the reference."
    )
    estimates = gate["comparisons"]
    if selected != ref:
        chosen = estimates[selected]
        primary += (
            f" The simultaneous {confidence} calibration bounds permit at most "
            f"{_value(chosen['upper_excess_nmse'])} additional mean NMSE per returned model and "
            f"guarantee at least {_value(chosen['lower_fits_saved'])} fewer fits per task on this population."
        )
    policy_rows = []
    for key in (ref, *design["comparators"], *design["gain_cutoffs"]):
        scored = audit[key]
        bound = estimates.get(key, {})
        policy_rows.append(
            [
                _policy(key, design),
                _value(bound.get("upper_excess_nmse", 0.0)),
                _value(bound.get("lower_fits_saved", 0.0)),
                _value(scored["mean_nmse"]),
                _value(scored["mean_excess_nmse"]),
                f"{scored['fits']:,}",
                f"{base['fits'] - scored['fits']:,}",
            ]
        )
    policies = _table(
        [
            "Stopping policy",
            "Upper excess NMSE",
            "Lower fits saved / task",
            "Audit NMSE",
            "Audit excess NMSE",
            "Audit fits",
            "Audit fits saved",
        ],
        policy_rows,
    )
    groups = []
    for group in ("wide", "narrow"):
        r, g = base[group], got[group]
        groups.append(
            [
                group.capitalize(),
                r["tasks"],
                r["returned"],
                r["fits"],
                g["fits"],
                r["fits"] - g["fits"],
                _value(r["mean_nmse"]),
                _value(g["mean_nmse"]),
            ]
        )
    groups = _table(
        [
            "Fitting design",
            "Tasks",
            "Models returned",
            "Reference fits",
            "Selected fits",
            "Fits saved",
            "Reference NMSE",
            "Selected NMSE",
        ],
        groups,
    )
    estimates_rows = []
    edges = design["selection_score_edges"]
    for cell in sorted(cells, key=lambda row: (row["context"], row["bin"])):
        idx = int(cell["bin"])
        interval = (
            f"≤ {edges[0]:g}"
            if idx == 0
            else f"> {edges[-1]:g}"
            if idx == len(edges)
            else f"({edges[idx - 1]:g}, {edges[idx]:g}]"
        )
        estimates_rows.append(
            [
                cell["context"].capitalize(),
                interval,
                cell["n"],
                _value(cell["mean_gain"]),
            ]
        )
    learning = _table(
        [
            "Fitting design",
            "First fit selection NMSE",
            "Development tasks",
            "Estimated gain from second fit",
        ],
        estimates_rows,
    )
    return f"""<h1>How many fits can we save while preserving forecast accuracy?</h1>
<p>{primary}</p>
<section><h2>Choices under tighter and looser accuracy limits</h2>
<p>At each limit, calibration chooses the eligible policy with the largest lower confidence bound on mean fits saved per task. Eligibility requires a positive saving and an upper bound on the increase in mean forecast NMSE at or below the allowance. The bounds hold simultaneously at {confidence} confidence on the registered synthetic population. The reference has zero excess by definition and remains available at every limit.</p>
<figure><a href="accuracy-vs-fit-savings.png"><img src="accuracy-vs-fit-savings.png" alt="Audit fit savings and mean raw forecast NMSE at each calibrated allowance, with the primary allowance highlighted"></a>
<figcaption>Each row uses the policy selected on calibration tasks at that allowance. The plotted outcomes were measured separately on fresh audit tasks. The table gives the simultaneous calibration bounds.</figcaption></figure>
{_limits(selections, estimates, ref, audit, design)}</section>
<section><h2>Simple stopping rules and learned rules</h2>
<p>All rules first check both candidate powers in dx/dt = &minus;kx<sup>p</sup>. For a single surviving family they fit it. If both survive, they fit the three-halves power first. When a rule requests the second fit, separate selection events decide which of the two to return. A small first-fit selection score or a small estimated gain can trigger early stopping. Raw forecast NMSE is evaluated on four additional events after the choices are frozen.</p>
{policies}<p>The confidence columns use {gate["n_tasks"]:,} independent calibration tasks. The audit uses a separate {total:,}. Forecast means condition on the common return set. Fit counts include every task and a task with no surviving candidate incurs zero fits. A fit request evaluates a shared coefficient on a fixed 48-point grid. Fit savings describe model-construction work for fresh tasks once a policy is deployed.</p></section>
<section><h2>Where did stopping change the outcome?</h2>
{groups}<p>The narrow design uses a short fitting horizon and similar initial values. The wide design varies both the initial values and fitting horizon. The following development evidence is available to a learned rule when deciding whether to buy a second fit. A learned rule fits both survivors in cells with fewer than {design["minimum_development_tasks_per_cell"]} development tasks. Increasing a gain cutoff changes behavior only when it crosses the estimated gain of a sufficiently populated cell.</p>
{learning}</section>
<section><h2>What made the guarantee possible?</h2>
<p>Offline development used {design["counts"]["development"]:,} independently simulated tasks with outcomes for every qualifying candidate. Calibration and audit likewise evaluated all candidate outcomes so that the alternative decisions could be replayed on identical tasks. The full-information study computed {offline["development"]:,} qualifying grid fits during development, {offline["calibration"]:,} during calibration and {offline["audit"]:,} during the audit. Each was computed once and shared across all policies. The registered physical envelope supplies a finite upper bound of {design["raw_nmse_limit_for_proof"]:g} on raw NMSE. No clipping is used in the forecast comparison. The probability guarantee assumes independent draws from this simulator, a frozen policy menu, and identical return coverage. The fold-based T2 and basin benchmark populations have yet to qualify for this guarantee.</p></section>"""


def _tradeoff_figure(root: Path, design: dict, gate: dict, audit: dict) -> None:
    """Plot the performance on fresh tasks of the choice made at each margin."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    choices = gate["selections"]
    margins = [r["margin"] for r in choices]
    selected = [audit[r["selected"]] for r in choices]
    reference = audit[design["reference"]]
    savings = [
        100 * (1 - r["fits"] / reference["fits"]) if reference["fits"] else None
        for r in selected
    ]
    scores = [r["mean_nmse"] for r in selected]
    fig = Figure(figsize=(9.8, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(
        "Audit results at each calibrated accuracy margin",
        x=0.02,
        ha="left",
        fontsize=13,
    )
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.15})
    rows = list(range(len(margins)))
    axes[0].set_yticks(
        rows,
        [
            f"{m:g}  · primary" if m == design["primary_margin"] else f"{m:g}"
            for m in margins
        ],
    )
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[0].set_ylabel("Allowed mean NMSE increase", labelpad=12)
    for axis, values, title, unit in zip(
        axes,
        (savings, scores),
        ("Fit requests saved", "Forecast error on returned models"),
        ("Percent of reference fits", "Mean raw forecast NMSE"),
        strict=True,
    ):
        maximum = max((v for v in values if v is not None), default=0.0) or 1.0
        axis.set_xlim(-0.035 * maximum, 1.40 * maximum)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=12)
        axis.set_xlabel(unit, labelpad=6)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=2))
        axis.tick_params(axis="both", length=0, labelsize=9)
        axis.spines[["left", "top", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#9aa9ac")
        axis.grid(axis="x", color="#e4e9e7", linewidth=0.8)
        axis.set_axisbelow(True)
        for i, (margin, value) in enumerate(zip(margins, values, strict=True)):
            primary = margin == design["primary_margin"]
            color = "#0b665a" if primary else "#465b67"
            if primary:
                axis.axhspan(i - 0.42, i + 0.42, color="#e0f0e9", zorder=0)
            if value is None:
                axis.text(0, i, "Unavailable", va="center", color=color)
                continue
            axis.hlines(i, 0, value, color=color, alpha=0.48, linewidth=2)
            axis.scatter(value, i, color=color, s=36, zorder=3)
            label = f"{value:.1f}%" if unit.startswith("Percent") else f"{value:.6f}"
            axis.annotate(
                label,
                (value, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=9,
                fontweight="bold" if primary else "normal",
            )
    fig.savefig(root / "accuracy-vs-fit-savings.png", dpi=150)


def _real_replay(root: Path) -> str:
    """Display the separately archived benchmark comparison when it is present."""
    folder = root / "transfer"
    if not (folder / "summary.json").exists():
        return ""
    summary = sealed_read(folder / "summary.json")
    choices = sealed_read(folder / "choices.json")
    if choices["artifact_sha256"] != summary["choices"]:
        raise ValueError("Benchmark replay differs from its registered choices")
    table = []
    for key, label, metric in (
        ("basin/forecast", "Basin, forecast objective", "Published validation NMSE"),
        ("basin/1mm", "Basin, 1 mm requirement", "Published validation NMSE"),
        ("t2/forecast", "T2, forecast objective", "Disjoint training-event NMSE"),
    ):
        r = summary["summary"][key]
        f = r["fits"]
        m = r["mean_nmse_on_paired"]
        table.append(
            [
                label,
                f["fit_all"],
                f["score_001"],
                f"{r['returned'] - r['model_changes']} / {r['returned']}",
                f"{r['paired_assessed']} / {r['returned']}",
                metric,
                _value(m["fit_all"]),
                _value(m["score_001"]),
            ]
        )
    rows = _table(
        [
            "Panel and objective",
            "Fit all",
            "Stop rule",
            "Same endpoint / returned",
            "Scored / returned",
            "Paired metric",
            "Fit all mean",
            "Stop rule mean",
        ],
        table,
    )
    basin = summary["rows"]["basin/forecast"]
    missing = ", ".join(
        escape(r["panel"])
        for r in basin
        if r["fit_all"]["model"]
        and r["fit_all"]["forecast"]["status"] == "missing_archived_forecast"
    )
    missing_text = (
        f"The basin archive has no published validation score for {missing}."
        if missing
        else "Every returned basin model had a published validation score."
    )
    t2 = summary["rows"]["t2/forecast"]
    endpoints = {
        (r["panel"].rsplit("/", 1)[0], family)
        for r in t2
        for family in r["fit_all"]["fits"]
    }
    failed = sum(
        bool(r["fit_all"]["model"])
        and r["fit_all"]["forecast"]["status"] == "unqualified"
        for r in t2
    )
    paper = escape(relpath(PROJECT / "docs/PHASE_C_SCREENED_FAMILY_FITS.md", root))
    counts = summary["summary"]["t2/forecast"]
    return f"""<section><h2>Does a simple stopping rule transfer to archived benchmark fits?</h2>
<p>This separate replay uses the rule that stops when the first qualified fit has selection NMSE at most {choices["cutoff"]:g}. The learned synthetic rule was calibrated for recession tasks. Overlapping benchmark folds permit a paired descriptive comparison.</p>
{rows}
<p>{missing_text} The {counts["fits"]["fit_all"]} T2 fit opportunities reuse {len(endpoints)} unique fitted endpoints across selection rotations. Of {counts["returned"]} T2 returns, {failed} failed qualification on the separate assessment events. T2 scores use training events disjoint from fitting and selection within each episode.</p>
<p><a href="transfer/summary.json">Benchmark replay receipts</a> · <a href="{paper}">Fresh fits with deterministic early checks</a></p></section>"""


def render(root: Path) -> Path:
    """Verify inputs and build a standalone review document."""
    plan = sealed_read(root / "plan.json")
    policies = sealed_read(root / "policies.json")
    calibration = sealed_read(root / "calibration.json")
    summary = sealed_read(root / "summary.json")
    if (
        summary["plan"] != plan["artifact_sha256"]
        or policies["plan"] != summary["plan"]
    ):
        raise ValueError("Unmatched policy or plan identity")
    if (
        summary["policies"] != policies["artifact_sha256"]
        or calibration["policy"] != summary["policies"]
    ):
        raise ValueError("Unmatched learned policy")
    if (
        summary["calibration"] != calibration["artifact_sha256"]
        or summary["gate"] != calibration["gate"]
    ):
        raise ValueError("Reported calibration choice differs from sealed calibration")
    html = _body(
        plan["design"],
        summary["gate"],
        summary["audit"],
        policies["cells"],
        summary["offline_qualified_fits"],
    )
    html += _real_replay(root)
    _tradeoff_figure(root, plan["design"], summary["gate"], summary["audit"])
    links = " · ".join(
        f'<a href="{escape(f)}">{escape(c)}</a>'
        for c, f in (
            ("Method, assumptions and benchmark comparison", relpath(DOC, root)),
            ("Frozen design", "plan.json"),
            ("NMSE support proof", "nmse-support.json"),
            ("Learned policies", "policies.json"),
            ("Calibration", "calibration.json"),
            ("Audit", "summary.json"),
        )
    )
    path = root / "REPORT.html"
    path.write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Stopping with a forecast-accuracy constraint</title>
<style>{STYLE}</style></head><body><main>{html}</main><footer>{links}</footer></body></html>""",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(render(parser.parse_args().root))
