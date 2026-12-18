"""Make an offline report from the sealed joint mechanism comparison."""

import argparse
from html import escape
from math import exp
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image


def _pulse(design: dict) -> str:
    """Show the noiseless response of two specified rivals."""
    fig = Figure(figsize=(9.5, 2.9), layout="constrained")
    t = np.linspace(0, 8, design["samples_per_event"])
    on, off = design["pulse"]
    for ax, u in zip(fig.subplots(1, 2), design["amplitudes"], strict=True):
        response = np.exp(-np.maximum(t - off, 0) * 0.5) - np.exp(
            -np.maximum(t - on, 0) * 0.5
        )
        ax.axvspan(on, off, alpha=0.07, color=INK)
        ax.plot(t, u * response, color=GREEN, lw=2.8, label="Linear drive")
        ax.plot(
            t,
            2 * u / (1 + u) * response,
            color=RUST,
            lw=2,
            ls="--",
            label="Saturating drive",
        )
        ax.set(xlabel="Time", title=f"Input height {u}", ylim=(-0.05, 2.6))
        ax.spines[["top", "right"]].set_visible(False)
    fig.axes[0].set_ylabel("Response")
    fig.axes[0].legend(loc="upper left", frameon=False)
    return image(fig, "Exact overlap at height one and separation at height three")


def _control(r: dict) -> str:
    out = f"""<h2>Can the observations separate two hypotheses?</h2>
    <p>The hidden state follows dx/dt = k(f(u) - x) and the observation is
    y = du + gx + noise. In this example d = 0, g = 1 and k = 0.5. A linear
    drive f(u) = u and a saturating drive f(u) = 2u/(1+u) agree at both
    0 and 1. Raising the input to 3 separates them at the same coefficients.
    The shaded interval marks the pulse.</p>{_pulse(r["design"])}
    <h2>How often did a wrong requirement get low confidence?</h2>
    <p>In {r["draws"]:,} simulations, the true system was one of {r["models"]}
    equation and coefficient combinations. Each statement was independently
    flipped with probability 20%. A flag means the probability of the statement
    as supplied is at most 10%. This is an illustrative threshold.</p>"""
    labels = {
        "direct": "Immediate response",
        "memory": "Memory",
        "saturating": "Saturating memory",
        "pooled": "Individual statements",
        "all": "Whole specification",
        "consistent": "Logically possible specifications",
    }
    rows = []
    for k, name in labels.items():
        entry = r["assertions"][k]
        wrong, correct = entry["wrong"], entry["correct"]
        rows.append(
            [
                name,
                wrong["n"],
                f"{wrong['at_most_tenth']:.2%}",
                correct["n"],
                f"{correct['at_most_tenth']:.2%}",
            ]
        )
    out += table(
        ["Claim", "Wrong", "Flagged when wrong", "Correct", "Flagged when correct"],
        rows,
    )
    out += """<p>The whole specification is true when all three statements
    hold, including any negative ones. Saturating memory implies memory.
    A denial of memory plus a requirement for saturating memory therefore
    fails by logic alone. The final row excludes such combinations.</p>
    <h2>Probability accuracy</h2>
    <p>The Brier score averages squared differences between the reported
    probability and the true answer, 1 or 0. Lower is better. The last column
    shows the error from pretending that the statements are independent.</p>"""
    out += table(
        ["Information", "Individual", "Joint", "Product of marginals"],
        [
            [
                label,
                *[
                    f"{r['scores'][k][metric]:.5f}"
                    for metric in ("brier", "joint_brier", "product_brier")
                ],
            ]
            for k, label in [
                ("statements", "Statements alone"),
                ("after_a", "Statements + first pulse"),
                ("data", "Both pulses alone"),
                ("combined", "Statements + both pulses"),
            ]
        ],
    )
    m, c = r["missing"], r["challenge"]
    out += f"""<h2>What happens if the true explanation is missing?</h2>
    <p>Removing all saturating variants excluded the truth in {m["omitted_draws"]:,}
    simulations. In {m["omitted_overconfident"]:.1%} of these cases, one remaining
    model received at least 90% probability. A check of the final event alone
    missed most of these failures.</p>
    <p>We next asked whether the missing family contributes any response
    the restricted equations cannot reproduce. For the two pulses together,
    this adds {c["rank"]} independent directions. The last test uses those
    directions and requires a proposed alternative. All three tests use
    5% nominal significance and the known simulation noise.</p>"""
    out += table(
        ["Test", "Detects omitted saturation", "False alarm without saturation"],
        [
            [
                name,
                f"{row['true']}/{c['alternative']} "
                f"({row['true'] / c['alternative']:.1%})",
                f"{row['false']}/{c['null']} ({row['false'] / c['null']:.1%})",
            ]
            for k, name in [
                ("last_event", "Overall error on second pulse"),
                ("both_events", "Overall error on both pulses"),
                ("directional", "Distinct response on both pulses"),
            ]
            for row in [c["flags"][k]]
        ],
    )
    return out


def _factor(item: dict) -> str:
    value = item["log_bf"]
    if value is None:
        return "No alternative"
    if item["status"] == "same predictions":
        return "1 (identical)"
    if abs(value) > 12:
        return f"10^{value / np.log(10):.2f}"
    return f"{exp(value):.4g}"


def _name(q: dict) -> str:
    suffix = {
        "input": "any target",
        "path": q["target"],
        "delayed_path": q["target"] + " through a state",
    }
    return q["source"] + " → " + suffix[q["kind"]]


def _archive(root: Path, folds: dict) -> str:
    active = {k: v for k, v in folds.items() if v["status"] == "diagnostic"}
    out = f"""<h2>How much do the archived training events tell us?</h2>
    <p>{len(active)} of {len(folds)} folds had a locked model. We compared
    {sum(len(f["variants"]) for f in active.values())} diagnostic variants
    including those originals. The remaining folds had no selected fit.
    We used omitted training events only. The folds overlap.</p>
    <p><b>These comparisons test paths in the equations.</b>
    They leave broader biological, heat balance and conservation claims open.
    Model weights use equal starting mass for every attainable pattern of
    true and false claims. The noise scales are illustrative, so the numbers
    cannot quantify scientific certainty.</p>
    <p>Each factor compares predictions with and without the named path.
    Values above 1 favor inclusion. The middle column holds all other
    typed requirements true. A missing alternative can follow from logical
    implication or a limited search. The range spans twelve assumptions
    about error size, time correlation and the observation equation.
    Forecasts are compared after removing one common offset per output.
    The example assumes an error SD of 25% of the fitting scale, correlation
    length 5% of the event duration and a positive gain centered at 1
    with spread 0.25. Absolute odds are very sensitive to these assumptions.</p>"""
    for label, f in sorted(active.items(), key=lambda pair: -len(pair[1]["variants"])):
        g = f["grid"][0]
        items = []
        for i, q in enumerate(f["claims"]):
            entries = [row["comparisons"][i] for row in f["grid"]]
            ordered = sorted(entries, key=lambda c: c["log_bf"] or 0)
            items.append(
                [
                    _name(q),
                    _factor(entries[0]),
                    _factor(g["given_others"][i]),
                    _factor(ordered[0]) + " to " + _factor(ordered[-1]),
                ]
            )
        out += f"""<details{" open" if len(f["variants"]) > 10 else ""}>
        <summary>{escape(label)} · {len(f["variants"])} models ·
        {g["distinct_predictions"]} distinct forecasts</summary>
        <p>{escape(", ".join(f["events"]))}</p>"""
        out += table(
            ["Path", "Factor", "Given other claims", "Marginal factor range"], items
        )
        out += (
            "<p>Factor for all tested paths together against at least one "
            f"absent is {_factor(g['all'])}.</p>"
        )
        if f["untested"]:
            out += (
                "<p>Outside this comparison<br>"
                + "<br>".join(map(escape, f["untested"]))
                + "</p>"
            )
        bank = sealed_read(root / label / "rivals.json")["result"]
        if [r["id"] for r in bank["variants"]] != [v["id"] for v in f["variants"]]:
            raise ValueError("Mismatched equation bank")
        out += "<details><summary>View fitted equations and changed terms</summary>"
        base = bank["variants"][0]["spec"]["formula"]["equations"]
        out += (
            "<pre>"
            + escape("\n".join(f"{k} = {s}" for k, s in base.items()))
            + "</pre>"
        )
        variations = []
        for variant in bank["variants"][1:]:
            eq = variant["spec"]["formula"]["equations"]
            edits = [f"{k} = {s}" for k, s in eq.items() if base[k] != s]
            variations.extend(edits)
        out += (
            "<p>Distinct alternative right hand sides</p><pre>"
            + escape("\n\n".join(sorted(set(variations))))
            + "</pre></details></details>"
        )
    return (
        out
        + "<p>No selected fit for "
        + escape(", ".join(sorted(set(folds) - set(active))))
        + ".</p>"
    )


def render(root: Path) -> str:
    result = sealed_read(root / "results.json")
    plan = sealed_read(root / "plan.json")
    if not plan["training_only"] or result["plan"] != plan["artifact_sha256"]:
        raise ValueError("Mismatched evidence plan")
    body = """
    <header>PHASE C &nbsp; / &nbsp; 18 DEC 2026 &nbsp; / &nbsp; TRAINING ONLY</header>
    <h1>Which mechanism claims can the data resolve?</h1>
    <p>Give each competing model a single weight. Add the weights of models
    satisfying an individual statement, or of those satisfying every statement
    together. An omitted mechanism can make these probabilities misleading.</p>"""
    body += _control(result["controls"])
    if result["folds"]:
        body += _archive(root, result["folds"])
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Joint assessment of mechanisms</title>"
        f"<style>{STYLE}</style><body>{body}</body></html>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (args.root / "REPORT.html").write_text(render(args.root))
