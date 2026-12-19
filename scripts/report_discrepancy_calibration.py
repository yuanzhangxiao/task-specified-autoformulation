"""Report checks of sensor variance, forecast coverage and claim reliability."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image

BASE = "fixed_0.25_0.05"
TITLES = {
    BASE: "Fixed 0.25 / 0.05",
    "shared": "Shared scale",
    "varying": "Variable scale",
}


def read(root: Path) -> dict:
    plan, data = (sealed_read(root / f"{k}.json") for k in ("plan", "results"))
    if (
        plan["training_only"] is not True
        or data["plan"] != plan["artifact_sha256"]
        or set(data["folds"]) != set(plan["folds"])
        or any(v["noise_sd"] != 0 for v in plan["protocols"].values())
    ):
        raise ValueError("Mismatched training plan")
    for key, v in data["folds"].items():
        if v["events"] != plan["folds"][key]["omitted"]:
            raise ValueError("Wrong event roster")
        if v["status"] == "assessed" and (
            v["methods"].keys() != plan["families"].keys()
            or any(
                len(p["checks"]) != len(v["events"])
                for method in v["methods"].values()
                for p in method.values()
            )
        ):
            raise ValueError("Incomplete calibration")
    return data


def aggregate(folds: dict, method: str, prior: str = "pattern") -> dict:
    """Give each scored event one vote, averaging outputs within the event."""
    events = [
        row
        for v in folds.values()
        if "methods" in v
        for row in v["methods"][method][prior]["checks"]
    ]
    metrics = ("point_coverage", "mean_covered", "mean_width", "mean_interval_score")
    if not events:
        return {"n": 0}
    return {
        "n": len(events),
        "log": float(np.mean([r["log_score"] for r in events])),
        **{
            k: float(np.mean([np.mean([y[k] for y in r["outputs"]]) for r in events]))
            for k in metrics
        },
    }


def _title(method: str) -> str:
    return TITLES.get(method, method.replace("fixed_", "Fixed ").replace("_", " / "))


def _band(values: list[float]) -> str:
    if min(values) >= 0.95:
        return "Support"
    if max(values) <= 0.05:
        return "Against"
    if min(values) <= 0.05 and max(values) >= 0.95:
        return "Reversal"
    return "Unresolved"


def sensitivity(folds: dict) -> list[dict]:
    """Separate within-protocol stability from sensitivity to removing an event."""
    result = []
    for name, f in folds.items():
        if "methods" not in f:
            continue
        all_runs = [p for v in f["methods"].values() for p in v.values()]
        shared = f["methods"]["shared"]["pattern"]
        for i, claim in enumerate(f["claims"]):
            title = claim["kind"].replace("_", " ") + " " + claim["source"]
            if claim["target"]:
                title += " → " + claim["target"]
            checks = [
                p["all_once"][i + 1] for p in all_runs + list(f["coarse"].values())
            ]
            smaller = [r["before"][i + 1] for p in all_runs for r in p["checks"]]
            odds = [
                v["log_odds"][i] for v in (f["coarse"]["16"], f["coarse"]["4"], shared)
            ]
            result.append(
                {
                    "fold": name,
                    "label": title,
                    "odds": odds,
                    "low": min(checks),
                    "high": max(checks),
                    "full": _band(checks) if None not in odds else "No rival",
                    "reduced": _band(checks + smaller)
                    if None not in odds
                    else "No rival",
                    "rmse": f["worst_error"][i],
                }
            )
    return result


def _rows(folds: dict, methods: list[str], prior: str = "pattern") -> str:
    rows = []
    for key in methods:
        a = aggregate(folds, key, prior)
        rows.append(
            [
                _title(key),
                a["n"],
                f"{a['log']:.3f}",
                f"{a['point_coverage']:.1%}",
                f"{a['mean_covered']:.1%}",
                f"{a['mean_width']:.3f}",
                f"{a['mean_interval_score']:.3f}",
            ]
        )
    return table(
        [
            "Error law",
            "Events",
            "Log score ↑",
            "Point coverage",
            "Mean coverage",
            "Mean interval width",
            "Interval score ↓",
        ],
        rows,
    )


def _breakdown(folds: dict) -> dict:
    return {
        k: {label: v for label, v in folds.items() if label.split("/")[0] == k}
        for k in sorted({s.split("/")[0] for s in folds})
    }


def figure(folds: dict, rows: list[dict]) -> Figure:
    """Show group coverage and the sensitivity of mechanistic conclusions."""
    fig = Figure(figsize=(11, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.08, 1]})
    tasks = _breakdown(folds)
    group = {k: r for k, v in tasks.items() if (r := aggregate(v, "shared"))["n"]}
    y = np.arange(len(group))
    for i, (law, color) in enumerate(zip(TITLES, (INK, GREEN, RUST), strict=True)):
        x = [100 * aggregate(tasks[k], law)["mean_covered"] for k in group]
        left.scatter(x, y + (i - 1) * 0.18, s=52, color=color, label=TITLES[law])
    left.axvline(90, color="#9bacc2", linestyle="--", lw=1)
    left.set(
        yticks=y,
        yticklabels=[f"{k}  ({r['n']})" for k, r in group.items()],
        xlim=(60, 103),
        ylim=(len(y) - 0.4, -0.55),
        xlabel="Event means inside 90% intervals (%)",
    )
    left.legend(loc="lower left", fontsize=9, frameon=False)
    left.set_title(
        "Coverage varies across tasks", loc="left", color=INK, fontweight="bold"
    )
    flips = [
        r
        for r in rows
        if None not in r["odds"]
        and min(r["odds"]) < -np.log(19)
        and max(r["odds"]) > np.log(19)
    ]
    for i, r in enumerate(flips):
        xs = np.asarray(r["odds"])
        right.plot(xs, [i] * 3, color="#bac6cc", lw=1.4, zorder=0)
        for j, (label, color) in enumerate(
            zip(
                ("Every 16th", "Every 4th", "All times"),
                (INK, GREEN, RUST),
                strict=True,
            )
        ):
            right.scatter(xs[j], i, s=56, color=color, label=label if i == 0 else None)
    right.axvline(0, color="#9bacc2", lw=1, linestyle="--", zorder=0)
    right.set(
        yticks=range(len(flips)),
        yticklabels=[r["fold"] + "\n" + r["label"] for r in flips],
        xlabel="Log odds of a mechanism being present",
        ylim=(len(flips) - 0.3, -0.55),
    )
    if flips:
        right.legend(
            loc="lower left", ncols=3, fontsize=8, frameon=False, columnspacing=0.8
        )
    right.set_title(
        "Reversals with denser sampling", loc="left", color=INK, fontweight="bold"
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#edf0f0")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, labelsize=9)
    return fig


def _format(x: float | None, pattern: str = ".3f") -> str:
    return "—" if x is None else format(x, pattern)


def _controls(data: dict) -> str:
    rep, control = data["replicates"], data["controls"]
    paired = table(
        ["True noise variance", "Estimated", "Shared squared error", "Estimated"],
        [
            [
                f"{s[k]:.4f}"
                for k in (
                    "noise_variance",
                    "estimated_noise_variance",
                    "shared_second_moment",
                    "estimated_shared_second_moment",
                )
            ]
            for s in rep["scenarios"]
        ],
    )
    scores = []
    challenge = []
    for d in control["settings"]:
        for method in ("statements", "iid", "mixture", "oracle"):
            s = d["scores"][method]
            a = s["confident"]
            scores.append(
                [
                    d["noise_sd"],
                    method,
                    f"{s['brier']:.5f}",
                    f"{s['joint_brier']:.5f}",
                    a["count"],
                    a["wrong"],
                    _format(a["predicted_error"], ".3%"),
                    _format(a["realized_error"], ".3%"),
                    _format(a["gap_se"], ".3%"),
                ]
            )
        direct = d["omitted_effect"]["by_claim"]["direct"]
        challenge.append(
            [
                d["noise_sd"],
                direct["count"],
                direct["wrong"],
                _format(direct["realized_error"], ".3%"),
            ]
        )
    return f"""<h2>Can we separate the two sources of error?</h2>
    <p>In each experiment the first instrument reports exactly the same series.
    The acquisition design changes how much error the two instruments share.
    With {rep["pairs"]:,} paired measurements, half the mean squared difference
    estimates independent sensor variance. The mean product of the two forecast
    errors estimates the shared squared error. A single reading is insufficient.</p>
    {paired}<p>These identities require independent, unbiased readings of the same
    underlying state with equal precision and a prediction fixed in advance.
    A shared instrument bias contributes to the shared error estimate.
    Different interventions do not qualify as repeated readings.</p>
    <h2>Does stated confidence agree with known mechanisms?</h2>
    <p>{control["draws"]:,} draws from {control["models"]} pulse-response systems per
    sensor setting. We reused the draws across settings. Each system has three fallible
    statements about direct, memory and saturation effects. Each statement is correct
    with probability 0.8. Pulses have amplitudes 1 and 3. The larger one distinguishes
    linear from saturating input responses. We add correlated discrepancy
    even when the independent sensor SD is zero.</p>
    <p>The statements row uses the prior and text. IID uses the correct total
    marginal variance and discards correlation. Mixture integrates over eight possible
    error laws, including the generating law. Oracle knows the exact law. Brier is
    mean squared probability error, lower is better. Joint scores all three statements
    being correct. A confident decision assigns either answer at least 95%.
    The last column is Monte Carlo uncertainty in the error gap, grouped by system.</p>
    {
        table(
            [
                "Sensor SD",
                "Method",
                "Brier",
                "Joint",
                "Confident",
                "Wrong",
                "Expected error",
                "Actual error",
                "Gap SE",
            ],
            scores,
        )
    }
    <h3>Failure when a missing effect mimics a rival</h3>
    <p>Keep the true direct coefficient d. Add (d* - d)u to the recorded output,
    choosing d* = 1 when d = 0 and d* = 0 otherwise. This reproduces a rival system
    exactly. We withheld that possibility from the mixture. Even independent sensors
    measuring this shared output cannot identify the original direct path.
    This is a constructed challenge, not an estimated failure rate in practice.</p>
    {
        table(
            ["Sensor SD", "Confident direct decisions", "Wrong", "Actual error"],
            challenge,
        )
    }"""


def render(root: Path) -> Path:
    data = read(root)
    folds = data["folds"]
    evaluated = {k: v for k, v in folds.items() if "methods" in v}
    methods = sorted(next(iter(evaluated.values()))["methods"])
    count = Counter(f["status"] for f in folds.values())
    checked = sum(len(v["events"]) for v in evaluated.values())
    rows = sensitivity(folds)
    strong = [sum(r[key] == "Support" for r in rows) for key in ("full", "reduced")]
    chart = figure(folds, rows)
    chart.savefig(root / "audit.png", dpi=145)
    odds = []
    audit = []
    for r in rows:
        x = r["odds"]
        if None not in x and min(x) < -np.log(19) and max(x) > np.log(19):
            odds.append(
                [
                    r["fold"],
                    r["label"],
                    *[f"{y:.1f}" for y in x],
                    _format(r["rmse"]["yes"]),
                    _format(r["rmse"]["no"]),
                ]
            )
        audit.append(
            [
                r["fold"],
                r["label"],
                f"{r['low']:.3%}",
                f"{r['high']:.3%}",
                r["full"],
                r["reduced"],
            ]
        )
    blocks = []
    for label, v in _breakdown(folds).items():
        n = aggregate(v, "shared")["n"]
        sub = _rows(v, list(TITLES)) if n else "<p>No evaluable folds.</p>"
        blocks.append(f"<h3>{escape(label)} · {n} events</h3>" + sub)
    roster = []
    for label, v in folds.items():
        status = v.get("reason") or v["status"]
        if v.get("diagnostic_only"):
            status += " · diagnostic only"
        roster.append(
            [
                label,
                status,
                v["slots"],
                ", ".join(v["events"]),
                _format(v.get("min_roster_rmse"), ".4g"),
                _format(v.get("max_solver_change"), ".4g"),
                " / ".join(v.get("untested", [])),
            ]
        )
    body = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>How much confidence should we place in a mechanism?</title>
    <style>{STYLE} .note{{background:#e6efeb;padding:.8em 1em}}</style>
    <header>PHASE C &nbsp; / &nbsp; TRAINING ONLY &nbsp; / &nbsp; CALIBRATION</header>
    <h1>How much confidence should we place in a mechanism?</h1>
    <p class="note">All archived measurement variances are zero. We modeled the
    remaining forecast error across interventions. <strong>{len(odds)} of {len(rows)}
    comparisons reversed with sampling density.</strong> Treat these mechanisms as
    unresolved. No specification or fitted equation has been changed.</p>
    <p>Across {len(folds)} folds, {count["no_model"]} had no fitted roster and
    {count["insufficient_calibration_events"]} had just one separate event.
    That left {checked} whole training events in {len(evaluated)} folds. For each
    check we held out all outputs of one event, learned model and error weights
    from the other assessment events in its fold, then scored the held-out event.
    Equation fitting used a disjoint group throughout.</p>
    <figure>{
        image(chart, "Coverage by task and reversals when changing sampling density")
    }
    <figcaption>Left · Nominal coverage is 90%. Parentheses count whole events.
    Right · Positive log odds favor the claim. We changed only which samples
    entered the assessment, retaining the initial and final times.</figcaption></figure>
    <h2>Where confidence breaks down</h2>
    <p>The shared error model allows different scales and correlations by output.
    We evaluated the same predictions on nested time grids as an exploratory
    check. The table shows natural log odds with equal prior mass per mechanism
    pattern. The last two columns compare the best available worst-case RMSE
    among models with and without each property, in units of the fitting scale.
    Worst case means the largest error over event and output combinations.
    The likelihood also rewards residuals whose shape resembles the assumed
    error process. A smoother residual can therefore outweigh a larger error.</p>
    {
        table(
            [
                "Fold",
                "Claim",
                "Every 16th",
                "Every 4th",
                "All times",
                "RMSE with ↓",
                "RMSE without ↓",
            ],
            odds,
        )
    }
    <p>{strong[0]} of {len(rows)} claim comparisons received at least 95% support
    across both priors and all error models on the full grid and the two additional
    sampling checks. Requiring support to persist after removing any one assessment
    event on the full grid left {strong[1]}. These are sensitivity checks. The same
    claim can recur across folds. No independent truth labels were used here.</p>
    <details><summary>All claims and sensitivity to assumptions</summary>
    <p>Low and high span the full grid experiments plus the two thinner grids.
    Reversal means probabilities on both sides of 5% and 95%. An event deletion
    can also remove the only informative intervention. We keep that check separate.</p>
    {
        table(
            ["Fold", "Claim", "Low", "High", "All events", "Also omit any event"], audit
        )
    }
    </details>
    <h2>How well do the predictive intervals transfer?</h2>
    <p>We average coverage within each event, then weight each event equally.
    Point coverage checks individual predictions. Mean coverage checks the mean
    of the post-initial observations of each output. Both use central 90% intervals.
    The interval score penalizes width plus 20 times the distance outside the
    interval. Log score measures joint forecast density per normalized reading.
    Large log scores can coexist with wide intervals for event averages.</p>
    {_rows(folds, list(TITLES))}
    <p>Fixed laws specify relative SD / correlation length as a fraction of event
    duration. Shared scale learns a distribution over SD, smoothness and length
    for each output. Variable scale adds a separate random multiplier for each
    event and output. Fitting scales are fixed upstream. Overlapping folds and
    related tasks prevent interpreting these counts as independent replications.</p>
    <details><summary>All error models and both priors</summary>
    <h3>Equal prior mass per mechanism pattern</h3>{_rows(folds, methods)}
    <h3>Equal prior mass per candidate slot</h3>{_rows(folds, methods, "candidate")}
    </details>{"".join(blocks)}
    {_controls(data)}
    <h2>Scope of the evidence</h2>
    <p>The two numerical integration grids provide a sensitivity diagnostic.
    We compare the largest normalized grid change anywhere on the roster against
    the smallest pooled normalized forecast RMSE achieved in that fold. This
    comparison cannot certify the exact solution or isolate parameter error.
    A claim with only one side represented has no rival to assess.</p>
    <details><summary>Events, solver sensitivity and untested requirements</summary>
    {
        table(
            [
                "Fold",
                "Status",
                "Forecast slots",
                "Events",
                "Min RMSE",
                "Max grid change",
                "Untested",
            ],
            roster,
        )
    }</details>
    <p>All archived comparisons are conditional on the frozen equations and
    parameter vectors. The full posterior counts each assessment event once.
    Cross-validation scores are used for evaluation only. No validation or test
    outcomes enter this report.</p><pre>Results {
        data["artifact_sha256"]
    }</pre></html>"""
    path = root / "REPORT.html"
    path.write_text(body)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(render(cli.parse_args().root))
