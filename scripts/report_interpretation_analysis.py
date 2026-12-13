"""Inspection report for the public interpretation replay and storage control."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import audit_sequential_contracts as replay
from scripts import diagnose_basin_difficulty as basin
from scripts import sequence_public_contract as seq
from scripts.report_public_interpretation import STYLE, _detail, _name, _table
from scripts.report_sequence_contract import _different


def _usage(frozen: dict, tasks: dict) -> dict:
    """Only count calls for the eight original prompts in the main comparison."""
    labels = {row["label"] for row in tasks.values() if not row["probe"]}
    previous = sealed_read(seq.prior.ROOT / "frozen.json")["provider"]
    single = seq.transport.audit(seq.prior.REFERENCE.parent)
    calls = {
        "single": [single[k] for k in sorted(labels)],
        "parallel": list(previous.values()),
        "sequential": [],
        "probes": [],
    }
    for step, receipts in frozen["usage"].items():
        ids = sealed_read(seq.ROOT / step / "index.json")["tasks"]
        originals = {
            v
            for k, t in ids.items()
            if not tasks[k]["probe"]
            for v in t["calls"].values()
        }
        for key, item in receipts.items():
            group = "sequential" if key in originals else "probes"
            calls[group].append(item)
    return {
        k: (len(a), sum(item["usage"]["total_tokens"] for item in a))
        for k, a in calls.items()
    }


def _reading_table(originals: list, usage: dict) -> str:
    table = []
    for key, title in (
        ("single", "One call"),
        ("parallel", "Independent questions"),
        ("sequential", "Sequential"),
    ):
        records = [row[key] for row in originals]
        labels = [x["field_matches"] for x in records]

        def ratio(population):
            return f"{sum(population)}/{len(population)}"

        def group(prefix, labels=labels):
            return ratio(
                [v for r in labels for k, v in r.items() if k.startswith(prefix)]
            )

        mechanisms = [
            all(v for k, v in r.items() if k.startswith(name + "."))
            for record, r in zip(records, labels, strict=True)
            for name in record["expected"]
            if name.startswith("m")
        ]
        calls, tokens = usage[key]
        table.append(
            [
                title,
                calls,
                f"{tokens:,}",
                group("inputs."),
                group("initialization"),
                ratio(mechanisms),
                group(""),
                ratio([t["status"] == "verified" for t in records]),
            ]
        )
    return _table(
        [
            "20B reading",
            "Calls",
            "Tokens",
            "Input use",
            "Initialization",
            "Complete mechanisms",
            "Fields",
            "Exact records",
        ],
        table,
    )


def _replay_table(rows: list) -> str:
    """Give earlier readers the same reconciliation opportunity."""
    table = []
    for source, name in (
        ("single", "One call"),
        ("parallel", "Independent"),
        ("sequential", "Sequential"),
    ):
        records = [r if source == "sequential" else r[source] for r in rows]
        cells = []
        for arm in ("policy", "hybrid"):
            results = [r[arm] for r in records]
            cells.extend(
                [
                    sum(x["exact"] for x in results),
                    sum(x["status"] == "executable" for x in results),
                ]
            )
        table.append([name, *cells])
    return _table(
        [
            "Original answers",
            "Policy agree",
            "Policy executable",
            "With role refinement agree",
            "With role refinement executable",
        ],
        table,
    )


def _language(root: Path) -> str:
    frozen = sealed_read(seq.ROOT / "frozen.json")
    old = sealed_read(seq.ROOT / "review.json")
    reviewed = sealed_read(root / "comparison.json")
    decisions = sealed_read(root / "decisions.json")
    if not (
        old["frozen"] == frozen["artifact_sha256"] == decisions["source"]
        and reviewed["decisions"] == decisions["artifact_sha256"]
        and reviewed["earlier"] == sealed_read(root / "earlier.json")["artifact_sha256"]
    ):
        raise ValueError("Mixed reading or decision records")
    originals = [v for v in old["tasks"].values() if not v["probe"]]
    usage = _usage(frozen, old["tasks"])
    page = """<section id="read">
    <h2>What improved when answers were passed forward?</h2>
    <p>Each of eight original texts counts once. They represent twelve variants.
    A mechanism counts only if all its fields agree with the review labels.
    An answer can describe the right relationship and miss a field needed by
    a particular equation constructor.</p>""" + _reading_table(originals, usage)
    page += """<p>On the three T2 texts and disconnected storage, independent
    questions recovered 3/7 mechanisms, sequential questions 5/7.
    All four of these sequential records had at least one field disagreement.</p>
    <p>All 42 original column types were recovered in the new inventory
    step. The two omitted use decisions concern a second external input. The
    reader understood that it was an input and remained uncertain whether it
    had to participate in the model.</p>
    <p>The shorter sequence changed the instructions, available choices and
    information flow. Each prompt received one draw per question. The combined
    outcome cannot isolate which change helped.</p></section>
    <section><h2>Which answers can the constructor use?</h2>
    <p>Of the four exact original readings, two require coupled nonlinear feedback
    and two require identifying the drivers of a three-part balance. The current
    constructor cannot supply these. Only the independent store compiled from
    the raw sequential answers. Repeating the endpoint as the affected stock
    changed its score but had no effect on its compiled equations.</p>
    <p>All three T2 texts received the answer “observed” for initialization.
    A target can have an observed starting value and a hidden quantity can
    require causal initialization in the same model. A single choice loses
    this distinction.</p>
    <h3>Retrospective replay of eight original texts</h3>
    <p>We applied the same procedure to each set of saved responses after examining
    the mistakes. No new prompts, fitted coefficients or validation scores were used
    to choose a reading.</p>
    <ol><li><b>Policy.</b> Treat an unclear input as required under an unqualified
    use instruction. Separate observed starting data from causal initialization
    of hidden states. Remove a repeated storage field only when the compiled contract
    is identical with and without that field.</li>
    <li><b>Role refinement.</b> If the text and roles give just one delayed
    removal with the same regulator and internal endpoint as a generic delayed
    path, propose that more specific reading. This adds a scientific interpretation.
    The additive formula chosen by the constructor remains an assumption.</li></ol>"""
    page += _replay_table([x for x in reviewed["tasks"].values() if not x["probe"]])
    page += """<p>The rule-based reader alone already supplied the four executable
    original contracts. The replay reproduced all their search inputs, excluding
    explanatory notes. This did not improve a forecast or add a new benchmark.
    Four exact readings still need equation support.</p></section>"""
    items = []
    details = []
    for key, row in reviewed["tasks"].items():
        entry = decisions["tasks"][key]
        reply = frozen["tasks"][key]
        expected = old["tasks"][key]["sequential"]["expected"]
        diff = _different(reply["reply"], expected)
        label = row["label"] + (" · reworded" if row["probe"] else "")
        role = "abstain" if not entry.get("rules") else "read"
        items.append(
            [
                label,
                _name(entry["reference"]),
                role,
                ", ".join(d[0] for d in diff) or "Agrees",
                row["raw_status"],
                row["policy"]["status"],
                row["hybrid"]["status"],
            ]
        )
        details.append(
            _detail(
                label + " · " + _name(entry["reference"]),
                {
                    "raw differences (field, reply, label)": diff,
                    "column discrepancies": reply.get("inventory_errors"),
                    "policy changes": entry["edits"],
                    "scientific changes": entry["specializations"],
                    "public evidence": entry.get("evidence"),
                    "raw reply": entry["original"],
                    "status": entry.get("abstention") or entry["hybrid"].get("detail"),
                    "family assumptions": entry.get("hybrid", {}).get(
                        "family_assumptions", []
                    ),
                    "inferred nonnegative": entry.get("hybrid", {}).get(
                        "inferred_nonnegative", []
                    ),
                    "family-specific auxiliary paths": entry.get("hybrid", {}).get(
                        "family_auxiliary_paths", []
                    ),
                    "matches previous search contract": row["hybrid"][
                        "matches_previous_contract"
                    ],
                },
            )
        )
    page += """<section><h2>Where did language matter?</h2>
    <p>The two deliberate wording changes were chosen because the rules abstained.
    With “in which plasma insulin controls”, 20B identified the disposal relationship
    that “through which plasma insulin regulates” had missed. With “Forecast” in
    place of “Predict”, it misclassified the remote inflow and initial depth.
    The inventory check abstained. These probes show both the potential and
    the fragility of a language interface.</p>"""
    page += _table(
        [
            "Text",
            "Variant",
            "Rules",
            "Raw field differences",
            "Raw compilation",
            "After policy",
            "After refinement",
        ],
        items,
    )
    page += """<p>Expand each record for the contributing clauses and changes. An
    auxiliary path selected by a family is recorded separately from the task.
    For example the anonymous hard regulator has no explicit nonnegative label.
    Its positive domain came from the tested loss model.</p>"""
    page += "".join(details) + _detail(
        "Numerical safeguards from the earlier search",
        reviewed["previous_training_guards"],
    )
    return page + "</section>"


def plot_bound(data: dict, folder: Path) -> Path:
    """Show the same three storms with the local water budget visible."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    condition = data["coupled"]
    curves = condition["noise0"]
    bound = condition["clean_local_bound"]["val"]["curves"]
    navy = "#173b53"
    teal = "#087c78"
    red = "#c44e26"
    gold = "#a26e10"
    fig, axes = plt.subplots(
        1, len(bound), figsize=(13, 4.55), sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.068, right=0.985, bottom=0.16, top=0.78, wspace=0.12)
    for ax, row, full, control in zip(
        axes[0],
        bound,
        curves["reference"]["curves"],
        curves["misspecified_control"]["curves"],
        strict=True,
    ):
        t = np.asarray(row["time"])
        y = np.asarray(row["observed_m"])
        cap = np.asarray(row["ceiling_m"])
        if not all(
            a["time"] == row["time"]
            and a["trajectory_id"] == row["trajectory_id"]
            and a["observed"][basin.DEPTH] == row["observed_m"]
            for a in [full, control]
        ):
            raise ValueError("Unmatched events")
        ax.fill_between(t, y, cap, where=y > cap, interpolate=True, color="#f6d6c8")
        ax.plot(t, cap, color=gold, ls="--", lw=1.6)
        ax.plot(t, control["predicted"][basin.DEPTH], color=red, lw=2)
        ax.plot(t, full["predicted"][basin.DEPTH], color=teal, lw=2.7)
        ax.scatter(
            t, y, facecolor="white", edgecolor=navy, s=11, zorder=5, linewidth=0.9
        )
        ax.set_title(
            f"{row['trajectory_id']}   ·   {row['exceedances']} above limit",
            fontsize=11,
            loc="left",
            color=navy,
            pad=10,
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e7")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=navy)
        ax.set_xlim(t[0], t[-1])
        ax.set_xticks(np.linspace(t[0], t[-1], 5))
        ax.set_xlabel("Time (minutes)", color=navy, labelpad=7)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Downstream depth (m)", color=navy, labelpad=8)
    fig.legend(
        handles=[
            Line2D([], [], label="Measured", marker="o", mfc="white", mec=navy, ls=""),
            Line2D([], [], label="With transfer", color=teal, lw=2.7),
            Line2D([], [], label="Refit without transfer", color=red, lw=2),
            Line2D([], [], label="Local inflow limit", color=gold, ls="--"),
            Patch(facecolor="#f6d6c8", label="Excess depth"),
        ],
        ncol=5,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
    )
    out = folder / "basin-water-balance.png"
    fig.savefig(out, dpi=132)
    plt.close(fig)
    return out


def _basin(folder: Path, source: Path) -> str:
    data = sealed_read(source / "scores.json")
    lock = sealed_read(source / "frozen.json")
    if lock["artifact_sha256"] != data["frozen"]:
        raise ValueError("Basin selection changed")
    results = data["conditions"]
    img = base64.b64encode(plot_bound(results, folder).read_bytes()).decode()
    rows = []
    for label, case, arm in [
        ("Coupled", "coupled", "reference"),
        (
            "Coupled data, transfer removed and refitted",
            "coupled",
            "misspecified_control",
        ),
        ("Independent", "independent", "reference"),
    ]:
        vals = results[case]
        row = [label]
        for noise in basin.NOISES:
            stats = vals[noise][arm]
            row.extend([f"{stats['nmse']:.5g}", f"{stats['rmse_mm']:.2f}"])
        row.append(f"{vals['validation_noise_reference']['rmse_mm']:.2f}")
        rows.append(row)
    page = """<section id="basins"><h2>Is the basin problem too easy?</h2>
    <p>The two prompts came from an earlier development design. The linked
    basins specify mechanisms in section D. The independent version uses
    unnumbered paragraphs. Both supply geometry, measured inflows and
    starting levels. The type of connection is given to the constructor.</p>
    <p>We removed upstream transfer and refitted the six local outlet options
    to the coupled observations. Each noise condition has its own six training
    events and three validation events. The schedules, surveyed geometry and
    initial depth agree across conditions. Training alone determined which of
    the six controls to score. None passed the original training error limit.</p>"""
    page += _table(
        [
            "Validation",
            "Clean NMSE",
            "Clean RMSE (mm)",
            "Noisy NMSE",
            "Noisy RMSE (mm)",
            "Noise alone (mm)",
        ],
        rows,
    )
    page += f"""<p>The noise column measures the discrepancy between clean and noisy
    observations. Noise was set to 1% of the training standard deviation, so
    its squared normalized scale is about 0.0001. This is a reference level.</p>
    <div class="scroll"><img src="data:image/png;base64,{img}"
    alt="Observed depths and refitted curves for each validation storm"></div>
    <h3>Even a closed outlet cannot supply the missing water</h3>
    <p>With only local runoff, initial depth h₀, constant area A and nonnegative
    discharge, depth is at most <b>h₀ + ∫ Q<sub>local</sub>(s) ds / A</b>.
    The fill shows measured water above that limit. Squared positive excesses,
    averaged and normalized by the training variance, bound the error of every
    such local-only model from below. We use clean observations and integrate
    linearly interpolated rates exactly at the sample times.</p>"""
    evidence = []
    for name, block in results.items():
        for split, t in block["clean_local_bound"].items():
            evidence.append(
                [
                    name.title(),
                    split,
                    f"{t['events_exceeding']}/{t['events']}",
                    f"{t['exceedances']}/{t['points']}",
                    f"{t['lower_bound']['nmse']:.5g}",
                ]
            )
    page += _table(
        [
            "Clean data",
            "Split",
            "Storms above limit",
            "Samples above limit",
            "NMSE lower bound",
        ],
        evidence,
    )
    page += """<p>The bound rules out the specified local-only explanation. Other
    unmeasured sources could explain added volume if allowed. The comparison
    does not establish a unique transfer law. The current family closely
    approximates the rating table used to generate data, and the public task already
    states the connection.</p>
    <h3>Design recommendation</h3>
    <p>Preserve these as a positive balance check and a negative control for
    invented transfer. Version any formatting changes separately. To test
    discovery, give both settings the same less explicit description of
    connectivity. For a harder forecasting task, vary upstream and local
    schedules independently, include storms close to the outlet threshold,
    and check sensitivity to unseen combinations. Keep physical requirements
    and post-selection diagnostics separate.</p></section>"""
    return page


def render(root: Path, source: Path) -> Path:
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Reading public requirements and testing the water balance</title>
    <style>{STYLE}</style><main><header><small>PHASE C / DEVELOPMENT EVIDENCE</small>
    <h1>What did 20B understand?</h1>
    <p>Sequential reading recovered more complete mechanisms. A separate replay
    asks which parts of the interpretation the runtime can check. The basin
    control tests how much upstream transfer matters to the forecast.</p>
    <a href="#read">Interpretation</a> · <a href="#basins">Basin experiment</a> ·
    <a href="../sequence-public-contract-20261213/REPORT.html">Original prompts</a>
    </header>"""
    page += _language(root) + _basin(root, source) + "</main></html>"
    out = root / "REPORT.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=replay.ROOT)
    cli.add_argument("--basins", type=Path, default=basin.ROOT)
    args = cli.parse_args()
    print(render(args.root, args.basins))
