"""Render the sealed conditional evidence study as a portable HTML document."""

from __future__ import annotations

import argparse
import base64
import json
from html import escape
from io import BytesIO
from math import log
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table

INK, GREEN, RUST = "#193654", "#007564", "#bd4d24"


def image(fig: Figure, description: str) -> str:
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=135)
    encoded = base64.b64encode(stream.getvalue()).decode()
    return f'<img alt="{escape(description)}" src="data:image/png;base64,{encoded}">'


def reliability(metrics: dict) -> str:
    fig = Figure(figsize=(9, 3.2), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.plot([0, 1], [0, 1], "--", color="#acb8bf", lw=1)
    for key, name, color, offset in [
        ("claim_AB", "Correlated errors", GREEN, -0.019),
        ("claim_AB_iid", "Assume independence", RUST, 0.019),
    ]:
        bins = metrics[key]["calibration"]
        left.plot(
            [r["predicted"] for r in bins],
            [r["observed"] for r in bins],
            "o-",
            ms=4,
            color=color,
            label=name,
        )
        right.bar(
            [r["lower"] + 0.05 + offset for r in bins],
            [r["n"] for r in bins],
            width=0.036,
            color=color,
            label=name,
        )
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Reported pathway probability")
    left.set_ylabel("Fraction with pathway")
    right.set_ylabel("Simulations per bin")
    left.legend(fontsize=8, loc="upper left", frameon=False)
    return image(fig, "Calibration under the correct and independence error models")


def traces(item: dict, example: dict) -> str:
    events = example["events"]
    fig = Figure(figsize=(11, 4.1), layout="constrained")
    axes = fig.subplots(2, len(events), sharey="row", sharex="col", squeeze=False)
    for j, (name, event) in enumerate(zip(item["peak_change"], events, strict=True)):
        for i, fields in enumerate(
            (("observed", "predicted"), ("adjusted_observed", "adjusted_effect"))
        ):
            ax = axes[i, j]
            if i:
                ax.axhline(0, color="#b6c4c9", lw=0.7)
            else:
                ax.set_title(name, fontsize=10, color=INK)
            for field, color, style in zip(
                fields, (INK, GREEN), ("-", "--"), strict=True
            ):
                ax.plot(event["time"], event[field], style, color=color, lw=1.5)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if i:
                ax.set_xlabel(
                    "Time (min)" if item["question"]["output"] == "U" else "Time",
                    fontsize=9,
                )
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if not j:
                ax.set_ylabel(
                    ("Adjusted" if i else "Original") + " " + item["question"]["output"]
                )
    return image(
        fig, "Original and adjusted event traces for " + item["question"]["label"]
    )


def calibration(control: dict, bank: dict) -> str:
    scores = control["metrics"]
    tests = {
        "claim_only": "Statement alone",
        "claim_A": "Statement + event A",
        "claim_AB": "Statement + A + B",
        "AB": "A + B alone",
        "claim_AB_iid": "Statement + A + B, assuming independent samples",
    }
    out = f"""<h2>When the true mechanism is known</h2>
    <p>In {control["draws"]:,} simulations the equation was dx/dt = u - x, with
    y = offset + g x + noise. The prior puts 50% probability on g = 0.
    A fallible statement about the pathway is right 80% of the time.
    Learn the gain distribution on one pulse (A) and predict a second (B).
    Lower scores are better.</p>"""
    out += table(
        ["Information", "Brier score", "Log loss"],
        [
            [label, f"{scores[k]['brier']:.4f}", f"{scores[k]['log_loss']:.4f}"]
            for k, label in tests.items()
        ],
    )
    n = control["null_support"]
    out += f"""<figure>{reliability(scores)}<figcaption>The diagonal means
    that reported probabilities agree with observed frequencies. The right
    panel shows how often each probability range was used.</figcaption></figure>
    <p>Among {n["n"]:,} systems without the pathway, the two events gave a
    Bayes factor of at least 20 in <b>{n["AB"]:.2%}</b> under the true noise
    law and <b>{n["AB_iid"]:.2%}</b> when the same correlated measurements
    were treated as independent. Using only B after A, these numbers were
    {n["B_given_A"]:.2%} and {n["B_given_A_iid"]:.2%}. The threshold illustrates
    a false support bound. It is separate from the forecast gate.</p>
    <h2>What if the competing model is incomplete?</h2>
    <p>In another {bank["draws"]:,} simulations, y also responds immediately
    to the input. The memory decay rate is one of 24 possibilities shared
    across both events. Each analysis uses the same data. The last column
    concerns {bank["null_draws"]:,} systems with no memory effect and counts
    data evidence alone. The probability scores include the statement.</p>"""
    out += table(
        [
            "How the models were compared",
            "Brier score",
            "Log loss",
            "False support at BF ≥ 20",
        ],
        [
            [
                name,
                f"{m['brier']:.4f}",
                f"{m['log_loss']:.4f}",
                f"{m['false_support']:.2%}",
            ]
            for key, name in [
                ("both_paths", "Allow immediate response and average over rates"),
                (
                    "strongest_only",
                    "Report the most favorable rate after seeing A and B",
                ),
                (
                    "missing_direct",
                    "Leave out the immediate response and average over rates",
                ),
            ]
            for m in [bank["metrics"][key]]
        ],
    )
    return out


def example_row(item: dict) -> dict:
    return next(g for g in item["grid"] if "events" in g)


def details(name: str, item: dict, spreads: list) -> str:
    g = example_row(item)
    q = item["question"]
    title = escape(name + " · " + q["label"])
    out = f"""<details><summary>{title}</summary>
    <p>Tested coefficient <code>{escape(q["gain"])}</code> = {item["gain"]:.5g}.
    The common response matrix has rank {g["rank"]}.
    The upper panels show observations (navy) and locked forecasts (green).
    Temperature is in K and disposal in mg/kg/min.
    The lower panels compare the remaining observations with the remaining
    contribution of this term after removing the same set of competing
    responses from both. These are diagnostic residuals. Time runs horizontally.
    The initial reading is excluded.</p>{traces(item, g)}"""
    out += table(
        ["Error SD / training SD", "Correlation length / duration", "Remaining energy"]
        + [f"log₁₀ BF, spread {sd:g}" for sd in spreads],
        [
            [
                r["sd_fraction"],
                r["length_fraction"] or "independent",
                remaining(r),
                *[f"{v / log(10):.3f}" for v in r["log_bf"]],
            ]
            for r in item["grid"]
        ],
    )
    record = {k: v for k, v in item.items() if k != "grid"}
    return (
        out
        + "<details><summary>Equation, parameters and changes by event</summary>"
        + "<pre>"
        + escape(json.dumps(record, indent=2))
        + "</pre></details></details>"
    )


def remaining(g: dict) -> str:
    return (
        f"{g['information'] / g['unadjusted']:.2%}" if g["unadjusted"] else "No change"
    )


def archives(data: dict, plan: dict) -> str:
    pairs = [(n, q) for n, rows in data.items() for q in rows]
    out = """<h2>Six questions about five archived fits</h2>
    <p>Each model was fitted on 12 training events. Four omitted training
    events supply the contrast. A Bayes factor (BF) of 1 leaves the odds
    unchanged. Positive log₁₀ BF favors including the term. One unit means a
    tenfold change in odds. Values depend on the assumed error covariance.
    These are retrospective comparisons. The folds overlap and their factors
    must stay separate.</p>"""
    rows = []
    for name, item in pairs:
        g = example_row(item)
        low = min(x for b in item["grid"] for x in b["log_bf"])
        rows.append(
            [
                name,
                item["question"]["label"],
                sum(x > 0 for x in item["peak_change"].values()),
                remaining(g),
                f"{g['log_bf'][1] / log(10):.2f}",
                f"{low / log(10):.2f}",
            ]
        )
    out += table(
        [
            "Training split",
            "Tested contribution",
            "Events changed out of 4",
            "Energy remaining",
            "Example log₁₀ BF",
            "Smallest log₁₀ BF",
        ],
        rows,
    )
    out += """<p>Energy remaining is the fraction of the term's squared,
    noise-weighted contribution that the other adjustable terms cannot
    reproduce. The example uses an error SD of 25% of the fitting SD,
    correlation length 5% of each event and a gain multiplier centered at 1
    with spread 0.5. The minimum covers all 27 settings. These are sensitivity
    assumptions. Large values under an assumed noise model are poor grounds
    for exact scientific probabilities.</p>
    <p><b>T2.</b> The delayed effect competes with instantaneous predicted insulin
    and adjustable disposal terms. The extra filtered infusion term is a
    separate path into disposal. Its input is zero on all four omitted events.
    Its absence there tells us nothing about the pathway on a new infusion.
    The exposure used to fit the model cannot serve as independent evidence.</p>
    <p><b>CSTR.</b> Only the linear feed temperature term is tested.
    The model retains its other terms and fixed decay rates. In group 2
    even the quadratic feed temperature term has no variation.</p>"""
    return out + "".join(details(n, i, plan["spread"]) for n, i in pairs)


def render(root: Path) -> str:
    """Generate a report from the sealed results only."""
    result = sealed_read(root / "results.json")
    plan = sealed_read(root / "plan.json")
    if result["plan"] != plan["artifact_sha256"] or not plan["training_only"]:
        raise ValueError("Wrong evidence plan")
    body = """
    <header>PHASE C &nbsp; / &nbsp; TRAINING ONLY &nbsp; / &nbsp; 18 DEC 2026</header>
    <h1>Does this part of the fitted ODE explain anything unique?</h1>
    <p>Compare the contribution of one term with what the remaining terms
    can reproduce. The fitted model determines the predicted difference.
    A separate event supplies the evidence. A good fit alone cannot identify a
    pathway.</p>"""
    if result["comparisons"]:
        body += archives(result["comparisons"], plan)
    body += calibration(result["simulation"], result["mixture"])
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>ODE evidence for a specification</title>"
        f"<style>{STYLE}</style><body>{body}<p>Sealed result</p>"
        f"<pre>{escape(result['artifact_sha256'])}</pre></body></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (args.root / "REPORT.html").write_text(render(args.root))
