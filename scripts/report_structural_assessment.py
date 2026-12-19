"""Offline figures and decision audit for the training-only structural replay."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image

SCENARIOS = {
    "matched": "Original family",
    "cascade": "Extra hidden state",
    "hill": "Changed saturation",
    "both": "Both changes",
    "mixture": "Uniform mixture",
}


def contrasts(pairs: list) -> Figure:
    """Plot observed minus reference-event responses and the retained range."""
    fig = Figure(figsize=(11, 3.55 * ((len(pairs) + 1) // 2)), layout="constrained")
    axes = fig.subplots((len(pairs) + 1) // 2, 2, squeeze=False).ravel()
    for ax in axes[len(pairs) :]:
        ax.set_visible(False)
    for ax, (label, w) in zip(axes, pairs, strict=False):
        a, b = w["events"]
        x = w["times"]
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.16)
        ax.set_title(
            f"{w['source']}   →   {w['target']}    ·    {label}",
            loc="left",
            color=INK,
            fontsize=12,
            weight="bold",
        )
        ax.set_ylabel(f"Δ{w['target']}   ({b} - {a})")
        ax.set_xlabel("Time")
        if w["omissions"]:
            ax.axhline(0, ls=":", lw=2, color=RUST, label="Input omitted")
        ax.fill_between(x, w["low"], w["high"], color=GREEN, alpha=0.24)
        ax.plot(
            x,
            np.mean([w["low"], w["high"]], axis=0),
            color=GREEN,
            lw=2,
            label="Retained range midpoint",
            ls="--",
        )
        ax.plot(x, w["observed"], color=INK, lw=1.9, label="Measured")
        ax.scatter(w["time"], w["difference"], color=INK, s=26, zorder=4)
        ax.legend(ncol=3, loc="upper left", fontsize=8, frameon=False)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.18 * (hi - lo))
    return fig


def _forecast(group: str, records: list) -> list:
    row = [group, sum(len(r["events"]) for r in records)]
    for key in ("before", "predictive"):
        for stage in ("prior", "8", "full"):
            scores = [
                item["rmse"]
                for r in records
                for item in r["arms"]["pattern"][key][stage]
            ]
            row.append(f"{np.mean(scores):.5f}")
    return row


def _tests(controls: dict) -> str:
    rows, calibration = [], []
    for key, label in SCENARIOS.items():
        s = controls["scenarios"][key]["all"]["scores"]
        row = [label]
        for arm in (
            "narrow_windows",
            "narrow_full",
            "expanded_windows",
            "expanded_full",
        ):
            row.append(f"{s[arm]['brier']:.5f}")
        rows.append(row)
        for arm in ("narrow_full", "expanded_full"):
            c = s[arm]["confident"]
            calibration.append(
                [
                    label,
                    arm.split("_")[0],
                    c["wrong"],
                    c["count"],
                    *[
                        "—" if c[n] is None else f"{c[n]:.3%}"
                        for n in ("predicted_error", "realized_error")
                    ],
                ]
            )
    return (
        table(
            [
                "True dynamics",
                "Original · 8",
                "Original · full",
                "Expanded · 8",
                "Expanded · full",
            ],
            rows,
        )
        + "<details><summary>Errors at 95% confidence or higher</summary>"
        + table(
            [
                "True dynamics",
                "Full series",
                "Wrong",
                "Confident",
                "Expected error",
                "Actual error",
            ],
            calibration,
        )
        + "</details>"
    )


def render(root: Path) -> Path:
    """Use only the sealed report, including prior abstentions and individual losses."""
    plan = sealed_read(root / "plan.json")
    result = sealed_read(root / "results.json")
    folds = result["folds"]
    if (
        plan["artifact_sha256"] != result["plan"]
        or not plan["training_only"]
        or plan["folds"].keys() != folds.keys()
        or any(r["events"] != plan["folds"][k]["omitted"] for k, r in folds.items())
    ):
        raise ValueError("Invalid plan or folds")
    scored = {k: r for k, r in folds.items() if r["status"] == "assessed"}
    pairs, proofs, roster, event_rows = [], [], [], []
    groups, single, reversals = {}, {}, []
    for label, r in folds.items():
        if label not in scored:
            roster.append([label, r["status"].replace("_", " "), "—", "—", "—"])
            continue
        panel = label.split("/")[0]
        groups.setdefault(panel, []).append(r)
        guard = r["guard"]
        kept = guard["kept"]
        names = []
        for claim, before, after in zip(
            r["claims"], r["original"], r["judgments"], strict=True
        ):
            name = claim["source"]
            if claim["kind"] != "input":
                name += (
                    " → "
                    + claim["target"]
                    + " ("
                    + claim["kind"].replace("_", " ")
                    + ")"
                )
            names.append(f"{name} {after}")
            if before == "reversal":
                evidence = guard["inputs"].get(claim["source"], {})
                gaps = evidence.get("excluded", {}).get("independent", {}).values()
                bound = max((w["error_bound"] for w in gaps), default=None)
                reversals.append(
                    [
                        label,
                        name,
                        f"{bound:.3f}" if bound is not None else "—",
                        "Unresolved" if after == "reversal" else after.capitalize(),
                    ]
                )
        roster.append(
            [
                label,
                "Diagnostic only" if r["diagnostic_only"] else "Assessed",
                f"{len(kept)}/{r['slots']}",
                len(set(r["diagnostic_edits"]) - set(kept)),
                ", ".join(names),
            ]
        )
        for source, d in guard["inputs"].items():
            for target, w in d["excluded"].get("independent", {}).items():
                h = d["excluded"].get("current_only", {}).get(target)
                proofs.append(
                    [
                        label,
                        f"{source} → {target}",
                        " / ".join(w["events"]),
                        f"{w['time']:g}",
                        f"{w['difference']:+.4f}",
                        f"{w['error_bound']:.4f}",
                        f"{w['tolerance']:.4f}",
                        f"{h['error_bound']:.4f}" if h else "—",
                    ]
                )
        for source, item in r["single_input"].items():
            single.setdefault((panel, source), []).append(item)
        pairs.extend((label, w) for w in r["replication"])
        arm = r["arms"]["pattern"]
        for j, event in enumerate(r["events"]):
            event_rows.append(
                [
                    label,
                    event,
                    *[
                        f"{arm[k][s][j]['rmse']:.5f}"
                        for k in ("before", "predictive")
                        for s in ("prior", "8", "full")
                    ],
                ]
            )
    forecast = [_forecast(k, v) for k, v in groups.items()]
    for name, records in [
        ("All", list(scored.values())),
        (
            "Excluding diagnostic folds",
            [r for r in scored.values() if not r["diagnostic_only"]],
        ),
    ]:
        if records:
            forecast.append(_forecast(name, records))
    stages = [
        "Before · prior",
        "Before · 8",
        "Before · full",
        "After · prior",
        "After · 8",
        "After · full",
    ]
    details = table(["Split", "Event", *stages], event_rows)
    statuses = Counter(s for r in scored.values() for s in r["judgments"])
    figure = ""
    if pairs:
        fig = contrasts(pairs)
        fig.savefig(root / "independent-contrasts.png", dpi=135)
        figure = (
            "<figure>"
            + image(fig, "Matched changes in separate training events")
            + (
                "<figcaption>The dot marks the largest observed gap. Shading spans "
                "the retained predictions, which can overlap closely. Pair selection "
                "is descriptive.</figcaption></figure>"
            )
        )
    rows = [
        [
            label,
            w["source"],
            " / ".join(w["events"]),
            f"{w['time']:g}",
            f"{w['difference']:+.3f}",
            " to ".join(f"{v:+.3f}" for v in w["kept_range"]),
            w["omissions"],
        ]
        for label, w in pairs
    ]
    individual = [
        [
            panel,
            name,
            sum(len(x["8"]) for x in records),
            *[
                f"{np.mean([v for x in records for v in x[k]]):.5f}"
                for k in ("8", "full")
            ],
        ]
        for (panel, name), records in single.items()
    ]
    totals = table(["Decision", "Occurrences"], sorted(statuses.items()))
    n = sum(r["slots"] for r in scored.values())
    excluded = n - sum(len(r["guard"]["kept"]) for r in scored.values())
    edited = sum(
        len(set(r["diagnostic_edits"]) - set(r["guard"]["kept"]))
        for r in scored.values()
    )
    path = root / "REPORT.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which inputs must the model use?</title><style>{STYLE}
td:nth-child(n+3){{font-variant-numeric:tabular-nums}}h1{{color:#193654}}
aside{{background:#e6efeb;padding:1em;border-left:4px solid #11796f}}</style>
<header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header>
<h1>Which inputs must the model use?</h1>
<p><strong>First look for two runs that differ in only one input.</strong>
If a shared model would give the same output in both, at least one prediction
must miss by half the observed gap or more. Once that rules out omission,
the remaining question is how the input acts.</p>
<aside><strong>{excluded} of {n} forecast entries excluded.</strong>
{edited} of those entries came from deliberate changes to the original equations.
We could compare models on {len(scored)} of {len(folds)} training splits.
The other splits retain their earlier abstentions.</aside>
<h2>Where the earlier assessments disagreed</h2>
<p>For these claims, switching from eight time windows to every observation
reversed the earlier conclusion. Here we first ask what can be established from
the fitting events alone. A dash means the intervention check left the claim open.</p>
{table(["Split", "Claim", "Minimum error if omitted", "Decision"], reversals)}
<h2>1 &nbsp; Evidence from the fitting runs</h2>
<p>Require matching initial observations and preparation, other inputs, fixed
quantities and supplied auxiliary histories through the comparison time.
The allowance is {plan["fraction"]:.0%} of the fitting scale. It is a sensitivity
setting for detecting necessary responses. Surviving equations can still miss
observations by more than this allowance. The final column uses a comparison
where the current input values also agree. A differential output can itself
carry this memory.</p>
<p>For the reactor, Cf is feed concentration, Tf is feed temperature and Tjf
is jacket-feed temperature. T is reactor temperature in kelvin. An arrow means
that a response is needed, possibly through another variable.</p>
{
        table(
            [
                "Split",
                "Response",
                "Fitting pair",
                "Time",
                "Gap",
                "Omission floor",
                "Allowance",
                "Current-only floor",
            ],
            proofs,
        )
    }
<h2>2 &nbsp; Does the response recur on separate runs?</h2>
<p>These training events were reserved before fitting. The screen above had no
access to them. The ranges below use each surviving forecast separately.</p>
{
        table(
            [
                "Split",
                "Input",
                "Reserved pair",
                "Time",
                "Measured Δ",
                "Retained Δ",
                "No path",
            ],
            rows,
        )
    }
{figure}
<h2>3 &nbsp; What does the full series add?</h2>
<p>Mean event RMSE in units of the fitting scale, with equal weight per event.
Lower is better. Each column predicts the entire event. “Prior” averages frozen
forecasts without learning from reserved events. “8” and “full” use the other
reserved events, summarized in eight windows or at every recorded time.
Model weights start with equal mass per mechanism pattern.</p>
{table(["Panel", "Events", *stages], forecast)}
<p>Before screening, the comparison includes deliberately altered equations
with missing inputs. The change measures the cost of keeping these alternatives
in the mixture. No coefficients were refitted. An average forecast may combine
several ODEs.</p>
{
        table(
            ["Panel", "Only input screened", "Events", "8 windows", "Full series"],
            individual,
        )
    }
<details><summary>Individual forecast errors</summary>{details}</details>
<h2>4 &nbsp; Decisions and abstentions</h2>
<p>Required means a matched intervention rules out omission. Support requires
at least 95% weight with both priors and both resolutions. A reversal means
the support switches direction at that threshold. We leave it unresolved.
A slot is a forecast before or after attempted recovery. Fallbacks can repeat.
The edited count identifies excluded diagnostic variants.</p>
{totals}
{
        table(
            [
                "Split",
                "Status",
                "Kept",
                "Edited exclusions",
                "Input or pathway and result",
            ],
            roster,
        )
    }
<h2>5 &nbsp; Simulated systems with known mechanisms</h2>
<p>{plan["draws"]:,} paired draws. Three statements per system concern direct
response, memory and saturation. An extra state changes response timing.
A different saturation curve changes sensitivity to larger inputs.
The expanded analysis averages over all four possibilities. The Brier score is
mean squared error of statement probabilities. Lower is better.</p>
{_tests(result["controls"])}
<p>The uniform mixture matches the expanded prior. Each fixed scenario tests
sensitivity. Both scenarios and statements share draws. These are simulated
probability errors, separate from benchmark forecast scores.</p>
<footer>Training audit · {result["artifact_sha256"][:16]}</footer></html>""")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(render(cli.parse_args().root))
