"""Render the training-only recovery and search audit without live data access."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, number, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image


def _controls(c: dict) -> str:
    """Separate a binary action from estimating all probabilities."""
    rows = []
    for d in c["decisions"]:
        v = d["exhaustive"]
        rows.append(
            [
                f"{d['risk']:.0%}",
                f"{d['mean_evaluated']:.3f}",
                d["ties"],
                f"{v['true_flags']:,} / {c['wrong']:,}",
                f"{v['false_flags']:,} / {c['correct']:,}",
                f"{v['empirical_risk']:.3%}" if v["issued"] else "—",
            ]
        )
    return (
        f"<h2>When we know the answer</h2><p>Each of {c['n']:,} simulated systems "
        f"is one of {c['models']} possible equations with fixed "
        "coefficients. We observe two pulses. "
        "The statements about immediate and delayed effects each "
        "have an independent 20% "
        "chance of being wrong. A review questions the conjunction of both statements. "
        "We know the noise distribution here.</p>"
        "<h3>Can we reach exactly the same decision as full scoring?</h3>"
        "<p>Stop once no remaining candidate can reverse the decision. Each non-tied "
        "answer matched the exhaustive comparison. The last column uses all reviews as "
        "the denominator. The previous column uses all correct specifications.</p>"
        + table(
            [
                "Review if P(correct) ≤",
                "Mean full scores",
                "Ties",
                "Wrong, flagged",
                "Correct, flagged",
                "False among reviews",
            ],
            rows,
        )
        + "<h3>What if the prior is wrong?</h3>"
        "<p>For each candidate, compare its likelihood with 5% of one common "
        "predictive mixture. Keep the candidate if its likelihood is at least "
        "this large. Challenge a specification only if every compliant candidate "
        "is excluded. A single surviving compliant candidate blocks a challenge. "
        "The risk limit on exclusion applies under any true candidate in this "
        "comparison, even with a uniform mixture.</p>"
        + table(
            [
                "Predictive weights",
                "True model excluded",
                "Wrong, flagged",
                "Correct, flagged",
            ],
            [
                [name, g["true_row_lost"], g["true_flags"], g["false_flags"]]
                for name, g in c["guards"].items()
            ],
        )
        + "<h3>How much work to estimate every mechanism probability?</h3>"
        + table(
            [
                "Coordinates checked first",
                "Mean full scores",
                "Largest error over all claims",
                "Largest bound",
            ],
            [
                [
                    k,
                    f"{r['mean_evaluated']:.3f}",
                    f"{r['max_tv']:.4%}",
                    f"{r['max_error_bound']:.4%}",
                ]
                for k, r in c["scans"].items()
            ],
        )
        + f"<p>The {c['dimension']} measurements have predictions spanning {c['rank']} "
        "directions. Projection onto two of them bounds each "
        "remaining likelihood for the "
        "decision table. The second table varies that number and "
        "uses a one percentage point "
        "error allowance. All predictions were available up "
        "front. These counts exclude "
        "projection, prediction, fitting and the exhaustive check.</p>"
    )


def _continuous(path: Path) -> str:
    """Show the effect of changing only a prior in a fixed fast-response control."""
    record = sealed_read(path / "results.json")
    if record["plan"] != sealed_read(path / "plan.json")["artifact_sha256"]:
        raise ValueError("Inconsistent continuous study")
    rows = record["rows"]
    fig = Figure(figsize=(9, 3.1), layout="constrained")
    ax = fig.subplots()
    missing = [v for v in rows if v["design"] == "without_switches"]
    for i, v in enumerate(missing):
        ax.barh(i, v["review"], color=RUST)
        ax.barh(i, v["undecided"], left=v["review"], color="#dec4a2")
        ax.scatter(v["excluded_memory"], i, color=GREEN, zorder=3)
    ax.set_xlim(left=-0.02 * rows[0]["n"])
    ax.set_yticks(range(len(missing)), [f"{v['mass_above_32']:.3%}" for v in missing])
    ax.set_ylabel("Prior probability of rate > 32")
    ax.set_xlabel("Challenges to a correct memory mechanism")
    ax.grid(axis="x", alpha=0.2)
    return (
        "<h2>When a faster response hides between measurements</h2>"
        "<p>Here the true mechanism always has memory, with rate 60. "
        "We compare immediate response with all memory rates from 0.5 to "
        "infinity. Both families start equally likely. We vary only the "
        "distribution of speeds within the memory family. The graph omits "
        "the observations where the pulse switches on and off.</p>"
        + image(fig, "Challenges without switch measurements by speed prior")
        + "<p>Orange counts reviews from a posterior probability at most 5%. "
        "Tan marks unresolved integration bounds. The green dots show exclusions "
        "from the likelihood check over the entire family. With no switch readings, "
        "the two mechanisms can be almost indistinguishable.</p>"
        + table(
            [
                "Switches measured",
                "Prior P(rate > 32)",
                "Median P(memory)",
                "Reviews",
                "Unsettled",
                "Memory excluded",
                "Direct excluded",
            ],
            [
                [
                    "Yes" if v["design"] == "complete" else "No",
                    f"{v['mass_above_32']:.3%}",
                    _range(v["median_interval"]),
                    v["review"],
                    v["undecided"],
                    v["excluded_memory"],
                    v["excluded_direct"],
                ]
                for v in rows
            ],
        )
        + f"<p>Each row uses the same {rows[0]['n']:,} noise draws. "
        "The two ends of each median bound reflect numerical integration "
        "over all speeds. Percentages are rounded. The 5% posterior rule "
        "controls average risk under its prior. A fixed fast rate can be "
        "rare under that prior.</p>"
    )


def _errors(folds: dict) -> str:
    """Visualize attainable errors, keeping all matched comparisons visible."""
    fig = Figure(figsize=(10, max(3.5, len(folds) * 0.4 + 1.3)), layout="constrained")
    left, right = fig.subplots(1, 2, sharex=True, sharey=True)
    for ax, key, title in [
        (left, "yes", "Meets all tested requirements"),
        (right, "no", "Violates at least one"),
    ]:
        for i, f in enumerate(folds.values()):
            values = [f["floors"][k][0][key] for k in ("start", "with_refits", "all")]
            ax.plot(values, [i] * 3, color="#c9cfd5", lw=2, zorder=1)
            for x, color, marker, size, name in zip(
                values,
                [INK, RUST, GREEN],
                ["o", "s", "o"],
                [85, 38, 12],
                ["Start", "Plus refits", "Plus other starts"],
                strict=True,
            ):
                if x is not None:
                    ax.scatter(
                        x,
                        i,
                        color=color,
                        s=size,
                        marker=marker,
                        label=name if i == 0 else None,
                    )
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Lowest worst-case error")
        ax.set_yticks(range(len(folds)), list(folds), fontsize=9)
    left.invert_yaxis()
    left.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, fontsize=9)
    return image(fig, "Smallest achievable forecast error in each frozen subset")


def _name(c: dict) -> str:
    if c["kind"] == "input":
        return f"Uses {c['source']}"
    return f"{c['source']} → {c['target']}" + (
        " via memory" if c["kind"] == "delayed_path" else ""
    )


def _range(xs) -> str:
    return " to ".join(f"{x:.3%}" for x in xs)


def _detail(label: str, fold: dict) -> str:
    names = ["All tested together", *map(_name, fold["claims"])]
    head = (
        f"<details><summary>{escape(label)} · "
        f"{escape(', '.join(fold['events']))}</summary>"
    )
    if fold["diagnostic_only"]:
        head += (
            "<p><b>Diagnostic only.</b> The original fit had no release approval.</p>"
        )
    if fold["untested"]:
        head += (
            "<p>Outside this assessment — "
            + escape(", ".join(fold["untested"]))
            + "</p>"
        )
    return (
        head
        + table(
            [
                "Statement",
                "Best with",
                "Best without",
                "P across assumptions",
                "Allow unfinished refits",
                "Largest shift from refits",
                "Largest shift from other starts",
            ],
            [
                [
                    name,
                    number(e["yes"]),
                    number(e["no"]),
                    _range(a["point_range"]),
                    _range(a["robust_range"]),
                    f"{a['max_refit_change']:.2%}",
                    f"{a['max_expansion_change']:.2%}",
                ]
                for name, e, a in zip(
                    names, fold["floors"]["all"], fold["audit"], strict=True
                )
            ],
        )
        + table(
            ["First allowed error", "Action among these forecasts"],
            [[f"{s['tolerance']:.9g}", s["action"]] for s in fold["path"]],
        )
        + "</details>"
    )


def _replay(all_folds: dict) -> str:
    folds = {k: v for k, v in all_folds.items() if v["status"] == "assessed"}
    missing = [[k, v["reason"]] for k, v in all_folds.items() if k not in folds]
    if not folds:
        return table(["No fit", "Reason"], missing) if missing else ""
    counts = Counter()
    for f in folds.values():
        counts.update(f["statuses"])
    cases = list(folds.values())
    n = sum(counts.values())
    paired = [
        (a, b)
        for f in cases
        for a, b in zip(f["records"][::2], f["records"][1::2], strict=True)
        if b["new_point"]
    ]
    better = sum(b["error"] < a["error"] for a, b in paired)
    alarms = sum(g["scale_warning"] for f in cases for g in f["grid"])
    claims = [a for f in cases for a in f["audit"][1:]]
    return (
        f"<h2>What protected refitting changed</h2><p>{len(folds)} of {len(all_folds)} "
        f"training splits supplied models. We ran {n} bounded recovery attempts. "
        f"Of {len(paired)} points that improved the fitting loss "
        "and preserved protected "
        f"responses, {better} lowered the worst forecast error on "
        "omitted training events. "
        "We kept the starting prediction in every comparison.</p>"
        + table(["Recovery outcome", "Count"], sorted(counts.items()))
        + "<p>Partial means the trial passed independent replay "
        "with better training loss "
        "but lacked a matching terminal solver result. Unresolved "
        "attempts supply no new point. "
        "No outcome certifies global optimality.</p>"
        + _errors(folds)
        + "<p>Each point is the minimum over a nested set of candidates of the largest "
        "post-initial RMSE across omitted events and outputs, divided by each output's "
        "training scale. Smaller is better. Coincident points "
        "share a center. The graph "
        "reports attainable errors after the fact. It does not select a forecast.</p>"
        + "<h2>Can a different search change the answer?</h2>"
        + table(
            [
                "Split",
                "Original",
                "Extra",
                "Optimization calls",
                "Refits needed for 1% bound",
                "Error-law alerts",
            ],
            [
                [
                    label,
                    f["variants"] - f["additional"],
                    f["additional"],
                    f["calls"],
                    f"{min(g['required_refits'] for g in f['grid'])} to "
                    f"{max(g['required_refits'] for g in f['grid'])}",
                    f"{sum(g['scale_warning'] for g in f['grid'])}/{len(f['grid'])}",
                ]
                for label, f in folds.items()
            ],
        )
        + f"<p>Across {len(claims)} individual comparisons, "
        f"{sum(a['point_review'] for a in claims)} fell below the 5% review threshold "
        "under every illustrated law and prior. "
        f"{sum(a['review_with_unsettled'] for a in claims)} "
        "still did when unfinished refits could change. "
        "The likelihood check also excluded "
        f"{sum(a['excluded_with_unsettled'] for a in claims)} "
        "after allowing for unfinished fits across all assumptions. We found "
        f"{alarms} error-law alerts "
        "including repeated checks across priors. <b>No change to "
        "any public requirement is authorized.</b></p>"
        + "<p>Refits needed is a retrospective calculation. It "
        "assumes known starting forecasts, "
        "an unknown second fit per variant, and only a maximum "
        "Gaussian likelihood for each "
        "unseen fit. Ranges span the 12 assumptions. Each alert "
        "means the best residual is "
        "unusually small or large under the assumed noise and fixed forecasts.</p>"
        + "<h3>Inspect each comparison</h3><p>We varied the error "
        "scale (10%, 25% or 50% of "
        "training scale), correlation length (5% or 20% of event "
        "duration) and how prior "
        "weight is divided (evenly by candidate or by pattern of "
        "claims). Intervals measure "
        "sensitivity. Shifts are absolute changes in probability. Actions assume fixed "
        "forecasts and the indicated error allowance, before "
        "accounting for fitting uncertainty.</p>"
        + "".join(_detail(k, v) for k, v in folds.items())
        + (table(["No fit", "Reason"], missing) if missing else "")
    )


def render(root: Path, continuous: Path | None = None) -> Path:
    """Read sealed inputs and produce a self-contained offline report."""
    r = sealed_read(root / "results.json")
    if r["plan"] != sealed_read(root / "plan.json")["artifact_sha256"]:
        raise ValueError("Inconsistent study identity")
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1">'
        "<title>How much model search is enough?</title>"
        f"<style>{STYLE}</style><header>AUTOFORMALISM · TRAINING ONLY</header>"
        "<h1>How much model search is enough?</h1>"
        "<p>Stop scoring when no unscored model can change the "
        "answer. A separate question "
        "remains even after exhaustive scoring. Could a missing "
        "equation or a better fit "
        "overturn the conclusion?</p>"
        + _controls(r["controls"])
        + (_continuous(continuous) if continuous else "")
        + _replay(r["folds"])
        + f"<footer><small>Study {escape(r['artifact_sha256'])}</small></footer></html>"
    )
    out = root / "REPORT.html"
    out.write_text(html)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--continuous", type=Path)
    print(render(**vars(cli.parse_args())))
