"""Display the shared edit policy and its sealed, training-only recovery trials."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import discovery_checks as checks
from autoformalism.staged_topology import content_hash
from scripts import export_input_revision_folds as export
from scripts import run_input_transfer as trial
from scripts import run_staged_fitting as old
from scripts.report_automatic_construction import STYLE
from scripts.report_input_revision import _detail
from scripts.report_t2_meal_revision_policy import _table


def _records(root: Path) -> tuple[dict, dict, dict]:
    plan = sealed_read(root / "plan.json")
    frozen = sealed_read(root / "frozen.json")
    summary = sealed_read(root / "summary.json")
    if (
        summary["frozen"] != frozen["artifact_sha256"]
        or frozen["plan"] != plan["artifact_sha256"]
        or frozen["cases"].keys() != summary["results"].keys()
    ):
        raise ValueError("Different decision or case set")
    cases = {}
    for k, sha in frozen["cases"].items():
        rec = sealed_read(root / "cases" / (k + ".json"))
        if rec["artifact_sha256"] != sha:
            raise ValueError("Changed case")
        cases[k] = rec["result"]
    return plan, summary, cases


def _plot(root: Path, scores: dict, warm: dict) -> str:
    """Pairwise insulin responses and every accepted reactor recovery."""
    fig = Figure(figsize=(11, 6.4), layout="constrained")
    left, right = fig.subplots(1, 2, width_ratios=[1, 1.13])
    entries = [
        (k, c)
        for k, c in sorted(scores.items())
        if c["kind"] == "control" and c["selected"] and c["task"].startswith("cstr-")
    ]
    for i, (_, v) in enumerate(entries):
        omitted = v["omitted"]
        x = [omitted[k]["nmse"] for k in ("before", "after", "original")]
        right.plot(x[:2], [i, i], lw=1.4, color="#bac6c9")
        for j, (name, color, symbol) in enumerate(
            [
                ("Input removed", "#c05d25", "o"),
                ("Repaired", "#017a70", "o"),
                ("Intact", "#263b53", "|"),
            ]
        ):
            right.scatter(
                x[j],
                i,
                color=color,
                marker=symbol,
                s=93 if j == 2 else 32,
                label=None if i else name,
                zorder=4,
            )
    right.set_yticks(
        range(len(entries)),
        [x["panel"].removeprefix("cstr-") + "   " + x["clamp"] for _, x in entries],
    )
    right.set_xscale("log")
    right.invert_yaxis()
    right.set_xlabel("NMSE on omitted events  ·  log scale")
    right.set_title("Reactor  /  all accepted controls", loc="left", pad=38)
    rows = old.construction.events(
        old.construction.PUBLIC / old.construction.TASKS["t2-easy"], "train"
    )
    for i, (key, v) in enumerate(sorted(warm["models"].items())):
        if v["task"] != "t2-easy":
            continue
        train = [r for r in rows if r["trajectory_id"] in v["fit_ids"]]
        if content_hash(train) != v["fit_data_sha256"]:
            raise ValueError("Fitting data changed")
        entry = sealed_read(root / "cases" / (key + ".json"))
        if entry["artifact_sha256"] != v["source"]:
            raise ValueError("Warm start changed")
        case = entry["result"]
        (pair,) = v["pairs"]
        for label, spec, color in [
            ("Before", case["parent"], "#c05d25"),
            ("Repaired", v["spec"], "#017a70"),
        ]:
            fit = {
                "parameters": spec["formula"]["parameters"],
                "scales": case["scales"],
            }
            curves = checks.replay(spec, fit, train, "train", v["contract"])["curves"]
            a, b = (
                {r["trajectory_id"]: r for r in curves}[pair[field]]
                for field in ("off", "on")
            )

            def diff(which, a=a, b=b):
                return [
                    y - x for x, y in zip(a[which]["I"], b[which]["I"], strict=True)
                ]

            if not i and label == "Before":
                left.plot(
                    a["time"],
                    diff("observed"),
                    color="#263b53",
                    lw=2.8,
                    label="Observed",
                    zorder=5,
                    ls=(0, (4, 2)),
                )
            left.plot(
                a["time"],
                diff("predicted"),
                color=color,
                alpha=0.74,
                lw=1.5,
                label=None if i else label,
            )
    left.set_title("Insulin  /  one training pair, seven fits", loc="left", pad=38)
    left.set_xlabel("Time (min)")
    left.set_ylabel("Difference between runs (pmol/L)")
    left.set_xlim(0, 300)
    for ax, which in [(left, "y"), (right, "x")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, pad=6)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            ncol=3,
            frameon=False,
            borderaxespad=0,
            fontsize=9,
            columnspacing=1,
        )
        ax.grid(axis=which, color="#dae5e4", lw=0.8)
        ax.set_axisbelow(True)
    path = root / "transfer.png"
    fig.savefig(path, dpi=152)
    fig.clear()
    return (
        '<img alt="Insulin differences and reactor errors" '
        'src="data:image/png;base64,' + b64encode(path.read_bytes()).decode() + '">'
    )


def _t2(cases: dict) -> str:
    table = []
    for k, c in cases.items():
        if c["kind"] != "natural" or c["task"] != "t2-easy" or not c["selected"]:
            continue
        before = c["finding"]["targets"]["I"]["pairs"][0]
        a = c["attempts"][c["selected"]]["audit"]
        after = a["targets"]["I"]["pairs"][0]
        table.append(
            [
                k,
                c["selected"],
                f"{before['predicted']:+.3f}",
                f"{after['predicted']:+.3f}",
                f"{before['rmse']:.3f}",
                f"{after['rmse']:.3f}",
                f"{c['before']:.6f}",
                f"{a['nmse']:.6f}",
            ]
        )
    return _table(
        [
            "Parent",
            "Edit",
            "Before, 44 min",
            "After, 44 min",
            "RMSE before",
            "RMSE after",
            "Fit NMSE before",
            "Fit NMSE after",
        ],
        table,
    )


def _controls(scores: dict) -> str:
    table = []
    for c in scores.values():
        if c["kind"] != "control":
            continue
        compare = c["omitted"]
        fields = [
            f"{compare[n]['nmse']:.6g}"
            if compare and compare[n]["nmse"] is not None
            else "—"
            for n in ("original", "before", "after")
        ]
        table.append(
            [
                c["parent_id"],
                c["clamp"],
                len(c["finding"]["pairs"]),
                c["selected"] or c["reason"],
                *fields,
            ]
        )
    return _table(
        ["Parent", "Removed", "Pairs", "Decision", "Intact", "Removed", "Repaired"],
        table,
    )


def report(root: Path, panels: Path) -> Path:
    """Build a self-contained review for the December four-task comparison."""
    plan, summary, cases = _records(root)
    scores = summary["results"]
    warm = sealed_read(root / "warm-starts.json")
    manifest = sealed_read(panels / "manifest.json")
    if warm["frozen"] != summary["frozen"]:
        raise ValueError("Different warm starts")
    observed = Counter((c["kind"], c["task"], c["reason"]) for c in scores.values())
    prep = []
    for k, r in manifest["panels"].items():
        t = r["parent_status_counts"]
        prep.append(
            [
                k,
                r["parents"],
                t.get("covered", 0),
                t.get("abstain", 0),
                t.get("proposed", 0),
                r["nominees"],
            ]
        )
    accepted = [
        v["omitted"]
        for v in scores.values()
        if v["selected"] and v["kind"] == "control"
    ]
    valid = [
        o
        for o in accepted
        if all(not o[n]["reasons"] for n in ("original", "before", "after"))
    ]
    better = sum(o["after"]["nmse"] < o["before"]["nmse"] for o in valid)
    intact = sum(o["after"]["nmse"] < o["original"]["nmse"] for o in valid)
    counts = _table(
        ["Case", "Task", "Outcome", "Count"],
        [[*k, n] for k, n in sorted(observed.items())],
    )
    models = []
    for k, v in warm["models"].items():
        models.append(
            _detail(k + " · fitted equation and initial values", v["spec"]["formula"])
        )
    medians = []
    for task in ("cstr-easy", "cstr-hard"):
        a = [
            v["omitted"]
            for v in scores.values()
            if v["selected"]
            and v["task"] == task
            and v["kind"] == "control"
            and v["omitted"] in valid
        ]
        if a:
            medians.append(
                [
                    task,
                    len(a),
                    *[
                        f"{median(o[n]['nmse'] for o in a):.6g}"
                        for n in ("original", "before", "after")
                    ],
                ]
            )
    columns = [
        "Panel",
        "Parents",
        "All inputs used",
        "Abstain",
        "Edited",
        "Fit requests",
    ]
    plot = _plot(root, scores, warm)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Can the same input repair work across tasks?</title><style>{STYLE}
    img{{width:100%;height:auto}}h1{{max-width:23em}}</style><main>
    <header>PHASE C &nbsp; / &nbsp; FOUR TASKS &nbsp; / &nbsp; TRAINING ONLY</header>
    <h1>Can the same input repair work across tasks?</h1>
    <p class="lead">The rule repaired {len(warm["models"])} existing models.
    In separate removal tests it reduced error on omitted events in {better} of
    {len(valid)} accepted, scorable cases. Only {intact} beat the intact model.</p>
    <p class="warning">All natural repairs used the same insulin intervention.
    The successful removal tests were on reactors. The original models came from
    different construction families. This experiment tests the repair step alone.</p>
    {plot}
    <p class="caption">Left, the same difference was used to fit all seven edits.
    Right, each row is a separate training panel and removed input. The dark tick
    is the original forecast before the input was removed. Lower is better.</p>
    <section><h2>One procedure</h2><p>Start with the graph and fitting events.
    Trace all external inputs to generated targets. For one unused input, pair events
    with the same observed starts, grid, fixed data and other inputs. Later auxiliary
    values may differ. Compare all targets in training standard deviations and try the
    equation with the largest unexplained difference. A change to a transformed
    output goes into its differential equation.</p>
    <p>Let v = u &minus; u(0), using the common starting value. Try a v, b Z or both,
    with τ dZ/dt = v &minus; Z and Z(0) = 0. Freeze all old coefficients. Fit only new
    coefficients using at most 100 residual evaluations per alternative. Favor the
    simplest adequate edit. Check pathways, numerical agreement and sampled domains.
    For every pair, require RMSE at most half the measured RMS and error at the
    largest change at most 20%. Require an improved response, at most 10% worse
    error on any event and original forecasts when the input stays at its reference.</p>
    {counts}</section>
    <section><h2>Natural omissions</h2>
    <p>The observed difference at minute 44 was +15.992 pmol/L. The measured input
    started changing at minute 30. Only groups A and D include both relevant events.
    The remaining training events used for evaluation had no infusion. Supplied
    tissue glucose and endogenous production also varied. The response to another
    dose remains unknown.</p>{_t2(cases)}
    <p>Four CSTR-easy parents lacked an explicit jacket-feed path. With measured
    jacket temperature available, all four already passed the response thresholds.
    Strict external-input coverage remains unresolved. The procedure declined to
    impose a gain for which these residuals gave little evidence.</p>
    {"".join(models)}</section>
    <section><h2>Deliberate removals</h2>
    <p>From each panel with an eligible complete pooled fit, start with the
    lowest fitting NMSE. Replace one external input throughout its equations
    by its common start value. Repeat for each input independently. The repair
    receives the damaged equations and measurements. It never sees the original
    term. The other fitted coefficients can retain information about the original
    model. This is an easier problem than discovering the whole equation.</p>
    <h3>Median omitted-event NMSE among successful repairs</h3>
    {_table(["Task", "Repairs", "Intact", "Removed", "Repaired"], medians)}
    <p>Three CSTR-hard jacket-feed trials missed the 20% peak rule. Basin events
    started at different depths. The method abstained on all four basin controls.
    No unconstrained source was added to the water balances.</p>
    {_controls(scores)}</section>
    <section><h2>Unfitted alternatives for Orion</h2>
    <p>This separate pass used only observed differences to nominate an equation.
    It had no parent simulations. Each of the 26 eligible parents generated three
    alternatives. Twelve reactor alternatives are useful controls for redundant
    paths. None of these 78 requests is a final model recommendation.</p>
    {_table(columns, prep)}
    </section>{_detail("Thresholds and source versions", plan)}
    <footer>Training decision SHA-256 · {escape(summary["frozen"])}</footer>
    </main></html>"""
    path = root / "REPORT.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=trial.ROOT)
    args.add_argument("--panels", type=Path, default=export.ROOT)
    opts = args.parse_args()
    print(report(opts.root, opts.panels))
