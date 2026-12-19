"""Verify paired executions and render a portable report of fit decisions."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image


def compare(left: dict, right: dict) -> Counter:
    """Check each omitted solve against its counterpart and check every winner."""
    if {k: v for k, v in left.items() if k != "profiles"} != {
        k: v for k, v in right.items() if k != "profiles"
    }:
        raise ValueError("Design or fitted winner changed")
    result = Counter()
    for x, y in zip(left["profiles"], right["profiles"], strict=True):
        action = x["action"]
        if y["action"] != "solve" or any(x[k] != y[k] for k in ("tau", "key", "prior")):
            raise ValueError("Comparison used a different search order")
        if action == "solve":
            if x != y:
                raise ValueError("Repeated solve changed")
        elif action in ("order", "caps"):
            if y["result"] == "eligible":
                raise ValueError("Feasible fit incorrectly rejected")
        elif action == "dominated":
            if y["result"] == "eligible" and not y["nmse"] > x["prior"]:
                raise ValueError("Dominance test missed a winner or tie")
        else:
            raise ValueError("Unknown action")
        result[action, y["result"]] += 1
    return result


def paired(root):
    """Read only matching, individually sealed checkpoints."""
    a, b = root / "screened", root / "exhaustive"
    plans = [sealed_read(p / "plan.json") for p in (a, b)]
    left, right = data = [sealed_read(p / "results.json") for p in (a, b)]
    if (
        [p["exhaustive"] for p in plans] != [False, True]
        or any(
            p["artifact_sha256"] != x["plan"] or not p["training_only"]
            for p, x in zip(plans, data, strict=True)
        )
        or any(
            plans[0][k] != plans[1][k]
            for k in ["parents", "comparison", "code", "runtime"]
        )
        or left["winners"] != right["winners"]
        or left["panels"].keys() != right["panels"].keys()
    ):
        raise ValueError("Unmatched comparisons")
    counts = Counter()
    for name in left["panels"]:
        panels = []
        for d, x in [(a, left), (b, right)]:
            snap = sealed_read(d / "panels" / f"{name}.json")
            if snap["upstream"] != content_hash([x["plan"], name]):
                raise ValueError("Profile identity changed")
            panels.append(snap["result"])
        counts.update(compare(*panels))
    if counts.total() != left["totals"]["attempts"]:
        raise ValueError("Incomplete comparison")
    return left, counts


def _plot(counts, tasks):
    fig = Figure(figsize=(10, 3.7), layout="constrained")
    a, b = fig.subplots(1, 2)
    for i, (reason, name) in enumerate(
        [
            ("solve", "Solved"),
            ("order", "Initial ordering"),
            ("caps", "Event error limits"),
            ("dominated", "Worse than incumbent"),
        ]
    ):
        n = sum(x for (k, _), x in counts.items() if k == reason)
        a.barh(name, n, color=INK if not i else GREEN)
        a.text(n + 30, i, f"{n:,}", va="center")
    a.set_xlim(right=a.get_xlim()[1] * 1.18)
    a.invert_yaxis()
    a.set_title("Fixed upstream dynamics", loc="left")
    for j, (key, title, color) in enumerate(
        [
            ("n", "All refits", INK),
            ("global", "Lowest error", GREEN),
            ("posterior", "Posterior", RUST),
        ]
    ):
        pos = [i + (j - 1) * 0.24 for i in range(len(tasks))]
        bars = b.barh(
            pos, [v[key] for v in tasks.values()], color=color, height=0.23, label=title
        )
        b.bar_label(
            bars,
            labels=[str(v[key]) if v[key] else "" for v in tasks.values()],
            padding=3,
        )
    b.set_yticks(range(len(tasks)), list(tasks))
    b.set_xlim(right=b.get_xlim()[1] * 1.1)
    b.invert_yaxis()
    b.set_title("Refits available and possible skips", loc="left")
    b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.29),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    for ax in (a, b):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    return image(
        fig,
        "Counts of solves and reasons for skipping, followed by refit counts by task",
    )


def render(root: Path) -> Path:
    """Report verification and a reproducible example with its actual weights."""
    left, counts = paired(root)
    path = root / "final"
    plan = sealed_read(path / "plan.json")
    data = sealed_read(path / "results.json")
    locked = sealed_read(path / "fitting.json")
    if (
        data["plan"] != plan["artifact_sha256"]
        or not plan["training_only"]
        or locked["plan"] != data["plan"]
        or locked["train"] != data["loss"]
    ):
        raise ValueError("Training roster changed")
    tasks = defaultdict(Counter)
    scenarios = []
    folds = []
    for k, v in data["loss"].items():
        s = tasks[k.split("/")[0]]
        if "variants" not in v:
            s.update(unavailable=1)
            continue
        p = data["posterior"][k]
        if any(
            d["bound"] > plan["epsilon"] or d["actual_mass"] > d["bound"] + 1e-10
            for d in p["scenarios"]
        ):
            raise ValueError("Posterior limit exceeded")
        s.update(
            {
                "n": v["variants"],
                "global": len(v["skipped"]),
                "history": v["history_only"],
                "within": len(v["within_pattern"]),
                "posterior": len(p["common"]),
                "calls": v["calls"],
                "saved": v["saved"],
                "mass": p["saved"],
                "folds": 1,
            }
        )
        scenarios.extend((k, d) for d in p["scenarios"])
        folds.append(
            [
                k,
                v["variants"],
                f"{v['start']:.6g}",
                f"{v['winner']:.6g}",
                f"{max(v['floor']):.6g}",
                len(v["skipped"]),
                len(p["common"]),
            ]
        )
    total = sum(tasks.values(), Counter())
    intervals = table(
        [
            "Split",
            "Scale",
            "Length",
            "Prior",
            "Skipped",
            "log Z",
            "log R",
            "Lower",
            "P evaluated",
            "Upper",
            "P full",
        ],
        [
            [
                name,
                x["sd"],
                x["length"],
                x["prior"],
                len(x["skipped"]),
                f"{x['log_z']:.6g}",
                "-∞" if x["log_r"] is None else f"{x['log_r']:.6g}",
                *[
                    f"{x[key][0]:.10g}"
                    for key in ["lower", "p_evaluated", "upper", "p_full"]
                ],
            ]
            for name, x in scenarios
        ],
    )
    k, d = max(scenarios, key=lambda item: item[1]["largest_error"])
    z = math.exp(d["log_z"])
    r = 0.0 if d["log_r"] is None else math.exp(d["log_r"])
    p, q = d["p_evaluated"][0], d["p_full"][0]
    t = left["totals"]
    head = [
        "Task",
        "Splits available",
        "Refits",
        "Equal histories alone",
        "Best overall",
        "Best by pattern",
        "Posterior",
    ]
    rows = [
        [
            name,
            f"{s['folds']}/{s['folds'] + s['unavailable']}",
            s["n"],
            s["history"],
            s["global"],
            s["within"],
            s["posterior"],
        ]
        for name, s in [*tasks.items(), ("Total", total)]
    ]
    text = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>When can we skip fitting?</title>
<style>{STYLE}</style><header>PHASE C · TRAINING ONLY · 18 DECEMBER 2026</header>
<h1>When can we skip fitting?</h1>
<p>For the fixed upstream trajectories, the algorithm avoided <b>{
        t["attempts"] - t["solve"]:,}
of {t["attempts"]:,}</b> constrained solves. A separate exhaustive execution reproduced
every fitted winner across {t["matched"]} equation forms and starts. When all shared
parameters can move, the number of safe omissions depends on the question.</p>
<figure>{_plot(counts, tasks)}<figcaption>Left, actual T2 solves. Right, retrospective
decisions on the archived full models. A zero with no available fits means the
pipeline had already abstained.</figcaption></figure>
<h2>1 · Change the output equation with upstream trajectories fixed</h2>
<p>For each set of terms we tried the same 25 lag values. The screen tests initial
ordering, whether a lag can beat the best eligible fit with those terms, and whether
all event limits can hold together. Each skipped lag is counted only once.
The columns show what the separate exhaustive run returned.</p>
{
        table(
            ["Action", "Eligible", "Inactive term", "Unresolved", "Total"],
            [
                [
                    name,
                    *[counts[a, w] for w in ("eligible", "inactive", "unresolved")],
                    t[a],
                ]
                for a, name in [
                    ("order", "Impossible ordering"),
                    ("dominated", "Worse than incumbent"),
                    ("caps", "Event limits impossible"),
                    ("solve", "Solved"),
                ]
            ],
        )
    }
<p>Some eligible lags are safely dominated for this objective. Solver failure alone
provides no proof of impossibility. The comparison checks every lag against the
same incumbent and compares all winning lags, coefficients and event scores exactly.</p>
{
        table(
            [
                "Parent",
                "Selected terms",
                "First NMSE",
                "Second NMSE",
                "Existing upstream concerns",
            ],
            [
                [
                    name,
                    w["key"],
                    *[f"{v:.7f}" for v in w["scores"]],
                    ", ".join(w["upstream_issues"]) or "None recorded",
                ]
                for name, w in left["winners"].items()
            ],
        )
    }
<h2>2 · Allow all shared coefficients to change</h2>
<p>These are possible skips out of a completed experiment. Equal histories alone and
best overall both protect the lowest fitting NMSE. Best overall also uses the affine
equation bounds. Best by pattern preserves a winner for every combination of
requirements met at the start. Posterior keeps probabilities within {
        plan["epsilon"]:.0%}
absolute error across every tested setting. Columns overlap.</p>
{table(head, rows)}
<p>The two objectives would save {total["saved"]:,} and {total["mass"]:,} of
{total["calls"]:,} recorded optimizer calls respectively, excluding verification and
the cost of the screen. The posterior calculation uses separate training events
after fixing the choices of equations, starts and recovery algorithm.</p>
<details><summary>Fitting errors and skip counts by training split</summary>
{
        table(
            [
                "Split",
                "Refits",
                "Best start",
                "Best after",
                "Largest lower bound",
                "Best overall skips",
                "Posterior skips",
            ],
            folds,
        )
    }</details>
<h2>3 · What the posterior bound buys</h2>
<p>Each variant gets two equally weighted predictions, its start and the result of
protected recovery. Z sums prior times likelihood for evaluated predictions.
R bounds the same sum for missing ones. The maximum possible absolute change for
any claim is R/(Z+R). The old bound using only the maximum likelihood permitted
{sum(len(x["baseline_skipped"]) for _, x in scenarios)} omissions across {
        len(scenarios)
    } assessments.</p>
<p>Example with the largest measured probability change across individual scans,
<b>{escape(k)}</b>. The error scale is {d["sd"]} times the fitting scale, correlation
length {d["length"]} of the event duration and weighting by {escape(d["prior"])}.
This scan omitted {len(d["skipped"])} recovery outcomes. The claim requires all
tested input and pathway conditions together.</p>
{
        table(
            ["Z", "R", "Maximum shift", "P evaluated", "P full", "Measured shift"],
            [
                [
                    f"{z:.8g}",
                    f"{r:.8g}",
                    format(d["bound"], ".6%"),
                    f"{p:.12f}",
                    f"{q:.12f}",
                    f"{abs(q - p):.3g}",
                ]
            ],
        )
    }
<details><summary>All {len(scenarios)} assessments of the joint claim</summary>
<p>Weights are given in natural logs. A log R of -∞ indicates that all fits were
requested. Scale multiplies the target scale and length multiplies the duration
of the event. The interval comes from the requested fits alone.</p>
{intervals}</details>
<p>The full value is an independent check. The calculation uses a finite roster,
drops common Gaussian normalization factors and assumes the specified error law.
Earlier residual checks questioned every tested law. This verifies computation,
leaving the scientific probability uncalibrated. The bounds hold mathematically
under the stated model assumptions. The code uses numerical margins, with no
formal enclosure of floating point error. No validation or test data were used.
</p></html>"""
    out = root / "REPORT.html"
    out.write_text(text)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
