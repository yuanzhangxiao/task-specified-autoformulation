"""Render the training-only Bayesian resolution audit as an offline report."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image
from scripts.response_resolution import CHOICES, STAGES

SCENARIOS = {
    "matched": "Directly recorded",
    "delayed": "One sample late",
    "smoothed": "Smoothed recording",
    "confounded": "Exact mimic",
}
LABELS = {
    "means": "Event means",
    "full": "Full series",
    "selected": "Inner selection",
    "windows": "8 windows",
    "extended": "Full + recording models",
}


def read(root: Path) -> dict:
    """Check archive coverage and the link to the frozen plan."""
    plan = sealed_read(root / "plan.json")
    result = sealed_read(root / "results.json")
    if (
        not plan["training_only"]
        or plan["artifact_sha256"] != result["plan"]
        or plan["folds"].keys() != result["folds"].keys()
        or plan["stages"] != list(STAGES)
    ):
        raise ValueError("Unexpected experiment or folds")
    for k, v in result["folds"].items():
        if v["events"] != plan["folds"][k]["omitted"]:
            raise ValueError("Changed evaluation events")
        if v["status"] == "assessed" and (
            len(v["claims"]) != len(v["sensitivity"])
            or any(
                len(a) != len(v["events"])
                for r in v["arms"].values()
                for a in r["predictive"].values()
            )
        ):
            raise ValueError("Incomplete assessment")
    return result


def _name(claim: dict) -> str:
    return (
        claim["kind"].replace("_", " ")
        + " "
        + claim["source"]
        + (" → " + claim["target"] if claim["target"] else "")
    )


def _pairs(folds: dict) -> list:
    """Illustrate each disputed input using the most separated prediction bands."""

    def gap(r):
        a, b = r["with"], r["without"]
        return max(0, a["min"] - b["max"], b["min"] - a["max"]) / abs(r["observed"])

    pairs = []
    for k, f in folds.items():
        for i, status in enumerate(f["sensitivity"]):
            if status != "reversal":
                continue
            options = [
                r
                for r in f["pairs"]
                if r["claim_index"] == i
                and r["observed"]
                and r["with"]
                and r["without"]
            ]
            if options:
                pairs.append((k, max(options, key=gap)))
    return pairs


def plot_pairs(folds: dict) -> Figure | None:
    pairs = _pairs(folds)
    if not pairs:
        return None
    fig = Figure(figsize=(10.6, 3.65 * ((len(pairs) + 1) // 2)), layout="constrained")
    axs = fig.subplots((len(pairs) + 1) // 2, 2, squeeze=False).flatten()
    for ax, (k, w) in zip(axs, pairs, strict=False):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        left, right = w["pair"]
        ax.set_title(
            f"{k}   •   {right} minus {left}",
            loc="left",
            color=INK,
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.plot(w["time"], w["difference"], label="Observed", color=INK, lw=2.1)
        for group, color, style in (("with", GREEN, "--"), ("without", RUST, ":")):
            d = w[group]
            ax.fill_between(w["time"], d["low"], d["high"], alpha=0.19, color=color)
            ax.plot(
                w["time"],
                np.mean([d["low"], d["high"]], axis=0),
                style,
                color=color,
                lw=2,
                label=f"{group.title()} {w['source']}",
            )
        ax.scatter(w["elapsed"], w["observed"], c=INK, zorder=3, s=25)
        ax.set_xlabel("Elapsed time")
        ax.set_ylabel("Difference in " + w["target"])
        ax.tick_params(length=0)
        ax.legend(fontsize=8.5, frameon=False, loc="best")
    for ax in axs[len(pairs) :]:
        ax.set_visible(False)
    return fig


def _odds(f: dict, i: int, prior: str = "pattern") -> list:
    path = f["arms"][prior]["path"]
    return [path[k]["log_odds"][i] for k in ("prior", *STAGES)]


def _fmt(x, fmt=".3f"):
    return "—" if x is None else format(x, fmt)


def _evidence(folds: dict) -> str:
    all_rows, flips, allocation, leaders = [], [], [], []
    for k, f in folds.items():
        for i, claim in enumerate(f["claims"]):
            name = _name(claim)
            row = [k, name, *[_fmt(x, ".2f") for x in _odds(f, i)]]
            all_rows.append([*row, f["sensitivity"][i]])
            if f["sensitivity"][i] != "reversal":
                continue
            flips.append(row)
            for keys, source in (
                ("targets", "outputs_effect"),
                ("events", "events_effect"),
            ):
                if f[source] is None:
                    continue
                terms = [
                    f"{key} {v[i]:+.1f}"
                    for key, v in zip(f[keys], f[source], strict=True)
                ]
                allocation.append([k, name, keys, ", ".join(terms)])
            for group, m in f["leading"][i].items():
                leaders.append(
                    [
                        k,
                        name,
                        group,
                        m["slot"],
                        _fmt(m["rmse"], ".4f"),
                        _fmt(m["second_difference_rms"], ".6f"),
                    ]
                )
    head = [
        "Fold",
        "Claim",
        "Prior",
        "Level",
        "Means",
        "2",
        "4",
        "8",
        "16",
        "32",
        "Full",
    ]
    return f"""<h2>When the evidence changes direction</h2>
    <p>Each column gives the natural log odds that a fitted model uses the
    indicated input or pathway. Positive values favor the property. An absolute
    value above 2.94 corresponds approximately to 95% confidence. The first
    update uses one overall level per output. The next uses a separate mean for
    each event, then averages over progressively shorter time windows. Full uses
    all post-initial readings. The change between columns isolates the evidence
    added by the finer observations conditional on the coarser summaries.</p>
    {table(head, flips)}
    <p>For each comparison, consider the leading full-resolution forecast on
    each side. The last column measures how abruptly the forecast error changes
    using the root mean square second difference. Compare it within one fold.
    It illustrates smoothness. The exact score uses a covariance matrix.</p>
    {table(["Fold", "Claim", "Group", "Slot", "RMSE", "Roughness"], leaders)}
    <details><summary>Which outputs and events drive the change?</summary>
    <p>Starting from eight windows, replace one group at a time with full data.
    Average the changes in log odds over all group orders. Each decomposition
    adds up to the same total. Do not add the event and output rows together.</p>
    {table(["Fold", "Claim", "Group by", "Contribution to log odds"], allocation)}
    </details><details><summary>All comparisons</summary>
    {table([*head, "Sensitivity"], all_rows)}</details>"""


def predictive(
    folds: dict, stage: str, *, nested: bool = False, prior: str = "pattern"
) -> dict:
    """Compute paired summaries on the same event roster for all compared stages."""
    rows = []
    for v in folds.values():
        arm = v["arms"][prior]
        for j, selection in enumerate(arm["selection"]):
            key = selection["stage"]
            if (nested or stage == "selected") and key is None:
                continue
            rows.append(arm["predictive"][key if stage == "selected" else stage][j])
    if not rows:
        return {"n": 0}
    result = {"n": len(rows)}
    for field in (
        "rmse",
        "level",
        "peak_magnitude",
        "peak_time",
        "terminal",
        "window_log_score",
    ):
        values = [r[field] for r in rows if r[field] is not None]
        result[field] = float(np.mean(values)) if values else None
    result["missing_peak"] = sum(r["missing_peak"] for r in rows)
    return result


def _scores(folds: dict) -> str:
    def row(group, subset, stage, nested=False):
        z = predictive(subset, stage, nested=nested)
        return [
            group,
            LABELS.get(stage, stage + " windows"),
            z["n"],
            *[
                _fmt(z.get(k), ".4f")
                for k in ("rmse", "level", "peak_magnitude", "peak_time", "terminal")
            ],
            z.get("missing_peak", "—"),
        ]

    groups = {s.split("/")[0] for s in folds}
    ordinary = {k: v for k, v in folds.items() if not v["diagnostic_only"]}
    rows = [row("All", folds, s) for s in CHOICES]
    for g in sorted(groups):
        sub = {k: v for k, v in folds.items() if k.split("/")[0] == g}
        rows.extend(row(g, sub, s) for s in ("8", "full"))
    rows.extend(row("Excluding diagnostic folds", ordinary, s) for s in ("8", "full"))
    nested = [
        row(group, sub, s, True)
        for group, sub in (
            ("Eligible", folds),
            ("Excluding diagnostic folds", ordinary),
        )
        for s in ("8", "full", "selected")
    ]
    head = [
        "Group",
        "Method",
        "Events",
        "RMSE",
        "Level",
        "Magnitude",
        "Timing",
        "End",
        "Missing peaks",
    ]
    return f"""<h2>Can these weights predict a different training event?</h2>
    <p>We froze the equations and coefficients fitted on an initial group of
    training events. Within a separate group, we omitted each whole event,
    updated the model weights on the others and scored their weighted forecast
    at <strong>every original time</strong> of the omitted event. This estimates
    forecast utility. The weighted curve need not correspond to one equation.</p>
    <p>Lower is better. RMSE is normalized by the original fitting scales and
    averaged across events. Level measures absolute error in the event mean.
    Magnitude and timing refer to the largest departure from the initial value.
    Timing is a fraction of the event duration. End is absolute final error.</p>
    {table(head, rows)}
    <h3>Choosing the resolution without using the scored event</h3>
    <p>For each outer omission, an inner leave-one-event-out comparison picked
    the resolution with the smallest average forecast RMSE. Two-event folds
    could not support this second split. The comparison below uses only the
    eligible events in all three rows of each group.</p>{table(head, nested)}"""


def _simulation(control: dict) -> str:
    rows = []
    for name, title in SCENARIOS.items():
        v = control["scenarios"][name]
        for key in ("level", "means", "windows", "full", "extended", "guard"):
            metric = v["scores"].get(key, {})
            a = metric["confident"] if metric else v["guard"]
            rows.append(
                [
                    title,
                    LABELS.get(key, key),
                    _fmt(metric.get("brier"), ".5f"),
                    _fmt(metric.get("improvement_se"), ".5f"),
                    _fmt(a["coverage"], ".1%"),
                    a["wrong"],
                    _fmt(a["predicted_error"], ".3%"),
                    _fmt(a["realized_error"], ".3%"),
                ]
            )
    return f"""<h2>What happens when we know the answer?</h2>
    <p>We drew {control["draws"]:,} systems from {control["models"]} pulse-response
    ODEs. Each has three statements about instantaneous response, memory and
    saturation. We reused the same draws and discrepancy paths across four
    conditions. There was zero independent sensor noise. In the last condition
    an omitted effect gives precisely the observations of a rival model.</p>
    <p>Full + recording models allows three recording processes with equal
    prior probability, shared between events. It includes the true recording
    process in the first three conditions by design. The guard requires
    agreement of eight windows and the full series at 95% confidence. We report
    full-series confidence among these retained decisions. Agreement alone
    cannot detect two explanations with identical recordings.</p>
    <p>Brier is the mean squared probability error. The standard error refers
    to its paired difference from full trajectories, grouped by simulated system.
    Coverage is the fraction of decisions meeting the confidence rule.</p>
    {
        table(
            [
                "Condition",
                "Method",
                "Brier",
                "Paired SE",
                "Coverage",
                "Wrong",
                "Expected error",
                "Actual error",
            ],
            rows,
        )
    }"""


def _pairs_table(folds: dict) -> str:
    rows = []
    for k, f in folds.items():
        for w in f["pairs"]:

            def bounds(a):
                return "—" if not a else f"{a['min']:.4g} to {a['max']:.4g}"

            rows.append(
                [
                    k,
                    w["source"],
                    w["target"],
                    " / ".join(w["pair"]),
                    ", ".join(w["differing_auxiliaries"]) or "None",
                    _fmt(w["elapsed"], ".4g"),
                    _fmt(w["observed"], ".5g"),
                    bounds(w["with"]),
                    bounds(w["without"]),
                    _fmt(w["bound"], ".4g")
                    if w["without_identical"] and w["isolated"]
                    else "—",
                    _fmt(max(w["preceding_max"].values()), ".3g"),
                ]
            )
    return table(
        [
            "Fold",
            "Input",
            "Output",
            "First / second",
            "Other varying signals",
            "Time",
            "Observed",
            "With",
            "Without",
            "Error floor",
            "Early gap",
        ],
        rows,
    )


def render(root: Path) -> Path:
    data = read(root)
    folds = {k: v for k, v in data["folds"].items() if v["status"] == "assessed"}
    if not folds:
        raise ValueError("Missing assessed folds")
    counts = Counter(s for f in folds.values() for s in f["sensitivity"])
    fig = plot_pairs(folds)
    chart = ""
    if fig is not None:
        fig.savefig(root / "contrasts.png", dpi=145)
        chart = f"""<figure>{image(fig, "Paired event predictions and observations")}
        <figcaption>For each disputed input, the plot shows the strongest
        separation of the two prediction ranges relative to the observed gap.
        Shading spans all predictions in each group. Lines show range midpoints.
        Time and output differences are in the original units.</figcaption></figure>"""
    rows = [
        [
            k,
            v.get("reason") or v["status"],
            ", ".join(v["events"]),
            v.get("diagnostic_only", "—"),
            " / ".join(v.get("untested", [])),
        ]
        for k, v in data["folds"].items()
    ]
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Which parts of a trajectory support a mechanism?</title>
    <style>{STYLE} .note{{background:#e6efeb;padding:1em}}</style>
    <header>PHASE C  ·  TRAINING ONLY  ·  BAYESIAN ASSESSMENT</header>
    <h1>Which parts of a trajectory support a mechanism?</h1>
    <p class="note"><strong>{counts["reversal"]} of {sum(counts.values())}
    comparisons reversed.</strong> Changing the time resolution can make a
    smoother forecast error outweigh a substantially smaller one. Keep
    disputed claims unresolved. A specification change needs separate evidence.</p>
    <p>The comparison uses the same forecasts, fitted parameters, discrepancy
    laws and training events at every resolution. We use every post-initial
    reading to form time averages. No validation or test outcome enters the
    analysis. No input or trajectory pair is chosen by name.</p>
    <h2>What the interventions show</h2>
    {chart}
    <p>If two observations differ by d, identical predictions miss at least
    one of them by |d| / 2. For a deterministic model with the same initial
    preparation, no other distinguishing controls or proxies, and a unique
    solution, omission of the only varying input forces identical forecasts.
    A pair with changing auxiliary signals cannot establish that necessity.</p>
    <details><summary>Matched pairs, forecasts and error floors</summary>
    <p>Pairs match initial target values, all fixed quantities, times and the
    other input schedules. Within each comparison we display the largest
    absolute post-initial separation, second minus first. The floor is shown
    for isolated pairs when every archived forecast without the input is
    identical across events. Early gap is the largest observed difference
    before the first differing input sample. These checks contribute no
    additional likelihood.</p>{_pairs_table(folds)}</details>
    {_evidence(folds)}
    <p>The main analysis assigns equal weight to mechanism patterns and then
    to forecasts within a pattern. We also checked equal forecast weights.
    The sensitivity label compares eight windows and the full series under
    both priors. A reversal spans 5% and 95%. Consistent support requires at
    least 95% across these checks. These thresholds describe sensitivity
    within the finite roster. They cannot establish a mechanism as true.</p>
    {_scores(folds)}
    {_simulation(data["controls"])}
    <details><summary>All training folds and remaining limitations</summary>
    <p>Diagnostic-only folds retain the original fitting warnings. Even
    consistently supported input use cannot establish an untested pathway.
    Training subsets overlap and related tasks share schedules.</p>
    {table(["Fold", "Status", "Events", "Diagnostic only", "Untested"], rows)}</details>
    <pre>Results {data["artifact_sha256"]}</pre></html>"""
    path = root / "REPORT.html"
    path.write_text(body)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    print(render(parser.parse_args().root))
