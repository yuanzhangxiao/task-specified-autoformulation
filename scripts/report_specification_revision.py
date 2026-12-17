"""Render a training-only audit of clauses, measured contrasts and fitted edits."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import common_admission as gates
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts.run_specification_revision import ROOT

STYLE = """
body{font:17px/1.48 system-ui;color:#132e38;margin:2.5rem auto;max-width:1050px;
padding:0 3% 5rem} h1,h2{letter-spacing:-.035em;line-height:1.18}
h2{margin-top:2.2em} h3,summary{color:#096658} p{max-width:84ch}
table{font-size: .89em;text-align:left;border-collapse:collapse;width:100%}
td,th{padding:.5em;border-bottom:1px solid #cddeda;overflow-wrap:anywhere}
th{background:#e7f5f1}summary{cursor:pointer;font-weight:650;padding:.6em 0}
img{max-width:100%}code,summary{overflow-wrap:anywhere}
div{overflow-x:auto}a{color:#025a97}small{color:#576573}
"""


def table(headings, rows):
    def row(values, tag):
        cells = "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
        return f"<tr>{cells}</tr>"

    return (
        "<div><table>"
        + row(headings, "th")
        + "".join(row(r, "td") for r in rows)
        + "</table></div>"
    )


def _chart(time, groups, marker, *, share_y=False):
    fig = Figure(figsize=(9, 3.0), layout="constrained")
    for i, (title, series) in enumerate(groups):
        ax = fig.add_subplot(1, len(groups), i + 1)
        for label, values, color in series:
            ax.plot(time, values, label=label, color=color, lw=2)
        ax.axvline(marker, color="#707070", ls=":", lw=1)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Time")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    if share_y:
        limits = [ax.get_ylim() for ax in fig.axes]
        for ax in fig.axes:
            ax.set_ylim(min(a for a, _ in limits), max(b for _, b in limits))
    with BytesIO() as f:
        fig.savefig(f, format="png", dpi=155)
        image = base64.b64encode(f.getvalue()).decode()
    return f'<img alt="Training event comparisons" src="data:image/png;base64,{image}">'


def _load(root):
    report = sealed_read(root / "report.json")
    result = {}
    for k in ("diagnosis", "interpreted", "portfolio"):
        if not report[k]:
            raise ValueError("Render the complete archived-reply and fit experiment")
        v = sealed_read(root / f"{k}.json")
        if (
            v["artifact_sha256"] != report[k]
            or v.get("diagnosis", report["diagnosis"]) != report["diagnosis"]
        ):
            raise ValueError("Mismatched analysis")
        result[k] = v
    return (
        report,
        result["diagnosis"],
        result["interpreted"]["tasks"],
        result["portfolio"]["branches"],
    )


def _examples(root, branches, settings, task, driver, case, advice):
    records = base.events(base.PUBLIC / settings["releases"][task], "train")
    item = settings["inputs"][task]
    if content_hash(records) != item["training"]:
        raise ValueError("Training references changed")
    events = {r["trajectory_id"]: r for r in records}
    out = [f"<h3>{escape(task)} · {escape(driver)}</h3>"]
    for target, w in case["evidence"]["excluded"].get("current_only", {}).items():
        a, b = (events[n] for n in w["events"])
        out.append(
            f"<p>At time {w['time']:g}, the input is {w['driver_values'][0]:g} "
            f"in both events. {escape(target)} differs by {abs(w['difference']):.3f}. "
            f"Equal predictions force at least one error of {w['error_bound']:.3f} "
            f"or more. The primary allowance is {w['tolerance']:.4g}.</p>"
        )
        groups = [
            (
                name,
                [
                    (r["trajectory_id"], r[k][name], color)
                    for r, color in ((a, "#166e68"), (b, "#bc522c"))
                ],
            )
            for name, k in ((driver, "inputs"), (target, "targets"))
        ]
        out.append(_chart(a["time"], groups, w["time"]))
    scores = []
    for success in advice["passing_edits"]:
        key, form, target = success["parent"], success["form"], success["target"]
        parent = branches[key]
        trial = sealed_read(root / "branches" / f"{key}.json")["result"]
        if content_hash(trial) != parent["replay"]:
            raise ValueError("Changed branch")
        child = trial["attempts"][form]
        pairs = trial["finding"]["targets"][target]["pairs"]
        after = child["audit"]["targets"][target]["pairs"]
        for x, y in zip(pairs, after, strict=True):
            scores.append(
                [
                    key,
                    form,
                    x["peak_time"],
                    *[
                        f"{v:.3f}"
                        for v in (
                            x["observed"],
                            x["predicted"],
                            y["predicted"],
                            x["rmse"],
                            y["rmse"],
                        )
                    ],
                ]
            )
            if len(scores) != 1:
                continue
            out.append(
                f"<p>Example from {escape(key)}, the first passing parent "
                f"by identifier. Each line shows {escape(x['on'])} minus "
                f"{escape(x['off'])}. Other supplied signals that changed include "
                f"{escape(', '.join(x['changed_auxiliaries']) or 'none')}.</p>"
            )
            a, b = events[x["off"]], events[x["on"]]
            observed = np.subtract(b["targets"][target], a["targets"][target])
            groups = []
            for label, m in [("Before", parent), ("After", child)]:
                replay = gates.replay(
                    m["spec"], m["fit"], records, "train", item["contract"]
                )
                if replay["reasons"]:
                    raise ValueError("Training replay failed")
                curves = {
                    r["trajectory_id"]: r["predicted"][target] for r in replay["curves"]
                }
                pred = np.subtract(curves[x["on"]], curves[x["off"]])
                groups.append(
                    (
                        f"{label} · {target}",
                        [
                            ("Observed", observed, "#193948"),
                            ("Predicted", pred, "#bc522c"),
                        ],
                    )
                )
            out.append(_chart(a["time"], groups, x["peak_time"], share_y=True))
    if scores:
        out.append(
            table(
                [
                    "Parent",
                    "Edit",
                    "Time",
                    "Observed",
                    "Before",
                    "After",
                    "RMSE before",
                    "RMSE after",
                ],
                scores,
            )
        )
    return "".join(out)


def render(root: Path) -> Path:
    report, diag, readings, branches = _load(root)
    settings = diag["settings"]
    t = report["totals"]
    out = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Can training events correct a requirement?</title><style>{STYLE}</style>
    <body><small>PHASE C &nbsp; / &nbsp; TRAINING ONLY</small>
    <h1>Can training events correct a requirement?</h1>
    <p>{t["tasks"]} supported tasks · {t["inputs"]} input requirements ·
    {t["clauses"]} controlled variants. The construction interpreter abstained on
    {t["unsupported"]} other tasks. Each analysis changes one input obligation in
    isolation. The five versions reuse the same trajectories.</p>
    <p><b>Conditional deduction</b> requires shared deterministic initialization,
    identical context and other supplied histories. If two observations differ by
    more than twice the allowed absolute error, a hypothesis predicting equality
    fails. Memory here means sensitivity to earlier input values. The measured
    state itself could carry that memory.</p>
    <p><b>Numerical support</b> means a fitted alternative improved the measured
    difference while preserving earlier safeguards. <b>Unresolved</b> leaves the
    scientific question open. Public prompts remain unchanged.</p>
    <h2>What the saved 20B interpreter actually said</h2>
    <p>Each row uses the archived input field. Shared reply identifiers denote one call.
    We show disagreements with the original input-use requirement.</p>"""
    ]
    differences, overview, details, examples = [], [], [], []
    for task, drivers in diag["tasks"].items():
        for driver, case in drivers.items():
            e = case["evidence"]
            hint = report["numerical"][task][driver]
            answer = readings[task]["inputs"].get(driver)
            if answer and answer["answer"] != "required":
                differences.append(
                    [
                        task,
                        driver,
                        readings[task]["label"],
                        answer["answer"],
                        answer["decision"]["judgement"],
                        hint["action"],
                    ]
                )
            proof = ", ".join(e["excluded"]) or "none"
            overview.append(
                [
                    task,
                    driver,
                    e["pairs"],
                    e["isolated_pairs"],
                    proof,
                    hint["confidence"]
                    if hint["parents_screened"]
                    else "no edit tested",
                ]
            )
            variants = table(
                ["Generated case", "Judgement", "Proposal", "Evidence"],
                [
                    [
                        k,
                        c["judgement"],
                        " or ".join(" / ".join(r) for r in c["proposal"]),
                        c["confidence"],
                    ]
                    for k, c in case["cases"].items()
                ],
            )
            details.append(
                f"<details><summary>{escape(task)} · {escape(driver)}</summary>"
                f"{variants}</details>"
            )
            if e["excluded"] or hint["passing_edits"]:
                examples.append(
                    _examples(root, branches, settings, task, driver, case, hint)
                )
    out.append(
        table(["Task", "Input", "Reply", "20B", "Data", "Fit review"], differences)
    )
    out.append("""<h2>What the trajectories show</h2>
    <p>For an isolated contrast the two panels show input and measured response.
    For an equation edit the two panels show the same measured difference
    before and after fitting. The dotted line marks the time used in the comparison.
    The same intervention can appear in several fits.</p>""")
    out.append(
        table(
            ["Equation amendment", "Number of trials"],
            [[k.replace("_", " "), v] for k, v in t["trials"].items()],
        )
    )
    out.append("""<p>Direct adds the current input to a derivative.
    Filtered adds an exponentially smoothed input. Both adds the two terms
    together. Each edit holds the original coefficients fixed.</p>""")
    out.extend(examples)
    out.append("""<h2>How much accuracy is required?</h2>
    <p>The table tests each eligible fit on the strongest paired contrasts.
    The bound checks whether each difference error is at most twice the allowed
    pointwise error. Passing is necessary but does not guarantee accuracy on both
    events. Limits are fractions of the training standard deviation per target.</p>""")
    tested = [b["checks"] for b in branches.values() if b.get("checks")]

    def passing(scale):
        ratio = scale / settings["error_sd"][0]
        n = sum(
            all(g["error_bound"] <= g["tolerance"] * ratio for g in checks)
            for checks in tested
        )
        return f"{n} / {len(tested)}"

    out.append(
        table(
            ["Fraction", "Input exclusions unchanged", "Fits inside all bounds"],
            [
                [
                    scale,
                    all(
                        c["sensitivity"][str(scale)]
                        == sorted(c["evidence"]["excluded"])
                        for task in diag["tasks"].values()
                        for c in task.values()
                    ),
                    passing(scale),
                ]
                for scale in settings["error_sd"]
            ],
        )
    )
    out.append("""<h2>Coverage and candidate decisions</h2>
    <p>A schedule pair shares start values and all other external inputs. An isolated
    pair also has equal auxiliary signals throughout. Each proof only needs equality
    through its reported time. No edit tested means no eligible single omission.</p>""")
    out.append(
        table(
            ["Task", "Input", "Pairs", "Isolated", "Excluded", "Fit evidence"], overview
        )
    )
    out.append("""<p>Reference requires an effect. Incomplete leaves all classes open.
    Incorrect forbids a response. Over-restrictive permits only dependence on the
    current value. Ambiguous presents current and history as separate possibilities.
    The names describe the changes, regardless of what the data show.</p>""")
    out.extend(details)
    out.append(
        '<p><a href="report.json">Summary</a> · <a href="diagnosis.json">Evidence</a>'
        ' · <a href="portfolio.json">Upstream fits</a></p></body></html>'
    )
    dest = root / "REPORT.html"
    dest.write_text("\n".join(out))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(render(parser.parse_args().root))
