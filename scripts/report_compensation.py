"""Plot a locked training rehearsal with levels, paired differences and controls."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, _detail, number, table

ARMS = {
    "focal": "Refit primary response only",
    "joint": "Also adjust upstream gain",
    "protected": "Protect all outputs",
    "shared_filter": "Reuse filter in readout",
}


def _plot(report, pair, units, revised_label="Revision"):
    """Compare paired and absolute predictions on the original sample grid."""
    records = {
        k: {r["event"]: r for r in report[k]["training_levels"]}
        for k in ("original", "revised")
    }
    on, off = pair["on"], pair["off"]
    rows = records["original"]
    t = np.asarray(rows[on]["time"])
    targets = sorted(rows[on]["observed"])
    fig = Figure(figsize=(11.4, len(targets) * 2.64 + 0.65), constrained_layout=True)
    axes = fig.subplots(len(targets), 2, squeeze=False)
    peaks = []
    for i, k in enumerate(targets):
        left, right = axes[i]
        for ax in (left, right):
            ax.grid(axis="y", color="#e1e6eb", lw=0.7)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.axvline(pair["peak_time"], color="#677782", ls=":", lw=1)
        left.set_ylabel(f"{k}  ({units.get(k, '')})")
        left.axhline(0, color="#8696a5", lw=0.65)
        for label, name, field, color, style, width in (
            ("Observed", "original", "observed", "#1a3040", "-", 2.8),
            ("Earlier fit", "original", "predicted", "#cb6128", "--", 1.9),
            (revised_label, "revised", "predicted", "#007a73", "-", 1.6),
        ):
            curves = records[name]
            y = np.asarray(curves[on][field][k])
            d = y - np.asarray(curves[off][field][k])
            peak = pair["start"] + int(np.argmax(abs(d[pair["start"] :])))
            peaks.append([k, label, number(d[peak]), number(t[peak])])
            left.plot(t, d, label=label, color=color, ls=style, lw=width)
            right.plot(t, y, color=color, ls=style, lw=width)
        if i == 0:
            left.set_title("Exposed minus control", loc="left", weight="bold", pad=14)
            right.set_title(
                "Absolute level in exposed event", loc="left", weight="bold", pad=14
            )
        if i == len(targets) - 1:
            left.set_xlabel("Time")
            right.set_xlabel("Time")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        frameon=False,
        loc="outside upper center",
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    image = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        '<figure><img alt="Differences and levels" '
        f'src="data:image/png;base64,{image}">'
        "<figcaption>The dotted line marks the primary observed peak. "
        "Overlapping curves can conceal errors shared by the two "
        "events.</figcaption></figure>"
        "<h3>Largest response and timing by output</h3>"
        + table(["Output", "Series", "Signed difference", "Time"], peaks)
    )


def _section(name, choice, scores):
    audit = choice["audit"]
    evidence = choice["evidence"]
    pick = evidence["nomination"]
    source = evidence["diagnostics"][pick["index"]]
    pair, base = source["pair"], source["channels"]
    names = sorted(base)
    selected = audit["selected"]
    trials, curves = [], {}

    def add(label, channels, score, nmse, calls, reason):
        trials.append(
            [
                label,
                *[
                    number(channels[k]["change_rmse"]) if channels else "—"
                    for k in names
                ],
                number(score),
                number(nmse),
                calls,
                reason,
            ]
        )

    add("Earlier fit", base, audit["base"], choice["original_nmse"], 0, "Reference")
    for key, arm in audit["arms"].items():
        r = arm["attempts"][arm.get("best", 0)]
        curves[key] = r
        reason = "Unconfirmed" if not arm["agreement"] else "Comparison"
        if arm["agreement"] and r["collateral"]:
            reason = "Lost accuracy on " + ", ".join(r["collateral"])
        if key == selected:
            reason = "Selected"
        if arm.get("confirmation", {}).get("violations"):
            reason = "Failed checks"
        add(
            ARMS[key],
            r.get("channels"),
            r.get("score"),
            r.get("training_nmse"),
            arm["calls"],
            reason,
        )
    channel = curves[selected]["channels"] if selected else base
    text = (
        f"<h2>{escape(name)}</h2><p>The training pair is "
        f"<b>{escape(pair['on'])}</b> minus <b>{escape(pair['off'])}</b>."
        f" The primary response of {escape(pair['target'])} peaks at time "
        f"{number(pair['peak_time'])}."
        f" The algorithm weakened the input from {escape(pair['driver'])} to "
        f"{escape(pick['other'])}."
        " Other supplied signals that differ are "
        + escape(", ".join(pair["changed_auxiliaries"]) or "none detected")
        + ".</p>"
    )
    if scores["original"].get("training_levels") and scores["revised"].get(
        "training_levels"
    ):
        text += _plot(scores, pair, choice["model"]["contract"].get("units", {}))
    text += "<h3>How much changed at the observed primary peak?</h3>" + table(
        ["Output", "Observed", "Earlier fit", "Joint refit", "Selected"],
        [
            [
                k,
                number(base[k]["observed_at_focal_peak"]),
                number(base[k]["predicted_at_focal_peak"]),
                number(
                    curves["joint"]
                    .get("channels", {})
                    .get(k, {})
                    .get("predicted_at_focal_peak")
                ),
                number(channel[k]["predicted_at_focal_peak"]),
            ]
            for k in names
        ],
    )
    text += "<h3>Which tradeoff triggered the revision?</h3>" + table(
        ["Retained gain", *[k + " difference RMSE" for k in names], "Opposing changes"],
        [
            [
                f"{p['fraction']:.0%}",
                *[
                    number(p["channels"][k]["change_rmse"]) if "channels" in p else "—"
                    for k in names
                ],
                p["opposed"],
            ]
            for p in source["probes"][pick["other"]]["trials"]
        ],
    )
    text += "<h3>What did two starts per alternative buy?</h3>" + table(
        [
            "Alternative",
            *[k + " difference RMSE" for k in names],
            "Paired loss",
            "Training NMSE",
            "Solver evaluations",
            "Result",
        ],
        trials,
    )
    text += (
        "<p>Paired loss averages squared difference errors scaled by the "
        "training variance of each output. Training NMSE uses all levels. "
        "Every alternative has up to 500 solver evaluations per start. "
        "Only the existing filter option adds a coefficient.</p>"
    )
    text += "<h3>Do the absolute errors move with the differences?</h3>" + table(
        [
            "Output",
            "Previous level RMSE",
            "New level RMSE",
            "Previous shared fraction",
            "New shared fraction",
        ],
        [
            [
                k,
                number(base[k]["level_rmse"]),
                number(channel[k]["level_rmse"]),
                number(base[k]["common_share"]),
                number(channel[k]["common_share"]),
            ]
            for k in names
        ],
    )
    text += (
        "<p>The shared fraction measures the share of mean squared level "
        "error common to the two events. A large fraction matters when the "
        "level error itself is large.</p>"
    )
    if selected:
        final = curves[selected]
        params = final["shot"]["parameters"]
        old = final["shot"]["initial"]
        first = audit["arms"][selected]["attempts"][0]["shot"]["initial"]
        text += (
            f"<p><b>{final['unchanged_events']} unexposed trajectories "
            f"unchanged.</b> Forecast route <b>{escape(choice['route'])}</b> "
            f"with {len(choice['revision_warnings'])} recurring feature "
            "warnings.</p>"
        )
        text += "<h3>Fitted changes</h3>" + table(
            ["Coefficient", "Earlier", "Selected"],
            [
                [k, number(first[k]), number(params[k])]
                for k in final["shot"]["keys"]
                if k in old
            ],
        )
        text += _detail(
            "Selected equations, initialization and fitted parameters",
            {
                "equations": choice["model"]["spec"]["formula"]["equations"],
                "initializers": choice["model"]["spec"]["formula"]["initializers"],
                "parameters": params,
            },
        )
        text += _detail("Remaining discrepancies", choice["revision_warnings"])
    return text + _detail(
        "Training evidence and numerical checks",
        {"evidence": evidence, "search": audit},
    )


def _strict(name, choice, scores, diagnosis):
    """Replay a separate training comparison without replacing a locked choice."""
    from scripts import run_compensation_rehearsal as stage

    if diagnosis.get("status") != "diagnostic":
        return ""
    rec = choice["evidence"]
    source = rec["diagnostics"][rec["nomination"]["index"]]
    pair = source["pair"]
    base = source["channels"]
    rows = []
    for key, label in (
        ("all_phases", "All response phases"),
        ("all_levels", "All phases and individual levels"),
    ):
        arm = diagnosis["arms"][key]
        checks = arm.get("admission", {}).get("violations")
        accepted = arm["agreement"] and checks == []
        rows.append(
            [
                label,
                arm["calls"],
                "Confirmed" if accepted else "Unconfirmed",
                number(arm["attempts"][0].get("training_nmse")) if accepted else "—",
                number(arm["attempts"][0]["windows"]["window_rmse"])
                if accepted
                else "—",
            ]
        )
    text = (
        f"<h2>{escape(name)} · Additional safeguards</h2>"
        "<p>This separate fitting diagnostic protects each response at its own "
        "extremes, reversal and tail. The second row also protects the level "
        "error of each output on each trajectory. Both rows retain the earlier "
        "checks. These comparisons leave the locked forecasts unchanged.</p>"
        + table(
            [
                "Extra constraints",
                "Evaluations",
                "Two starts",
                "Training NMSE",
                "Selected window RMSE",
            ],
            rows,
        )
    )
    strict = diagnosis["arms"]["all_levels"]
    if not strict["agreement"] or strict["admission"]["violations"]:
        return text
    first = strict["attempts"][0]
    if any(row["windows"]["violations"] for row in strict["attempts"]):
        raise ValueError("Changed strict replay")
    channels = first["channels"]
    text += (
        f"<p>Both starts passed {len(first['windows']['checks'])} checks. "
        "The table uses the first start. Values at the primary peak and "
        "errors over the entire response have separate columns.</p>"
        + table(
            [
                "Output",
                "Observed at peak",
                "Before",
                "Strict refit",
                "Before RMSE",
                "Strict RMSE",
            ],
            [
                [
                    k,
                    number(v["observed_at_focal_peak"]),
                    number(v["predicted_at_focal_peak"]),
                    number(channels[k]["predicted_at_focal_peak"]),
                    number(v["change_rmse"]),
                    number(channels[k]["change_rmse"]),
                ]
                for k, v in base.items()
            ],
        )
    )
    if scores["original"].get("training_levels"):
        model = choice["model"]
        _, train, _ = stage.study.engine._input(name.split("/")[0], choice["omitted"])
        e = stage.protected._engine(
            model["contract"],
            model["spec"],
            train,
            100,
            model["fit"].get("rk4_substeps", 2),
        )
        _, replay = e.replay({"parameters": first["shot"]["parameters"]})
        if stage.paths.paired_levels.assess(replay["curves"], pair) != channels:
            raise ValueError("Changed displayed curves")
        graph = {
            "original": scores["original"],
            "revised": {
                "training_levels": [
                    r | {"event": r["trajectory_id"]} for r in replay["curves"]
                ]
            },
        }
        text += _plot(graph, pair, model["contract"].get("units", {}), "Strict refit")
    return text + _detail("Stricter diagnostic parameters and evidence", diagnosis)


def render(root: Path, phases: Path | None = None) -> Path:
    lock = sealed_read(root / "locked.json")
    assessment = sealed_read(root / "assessment.json")
    plan = sealed_read(root / "evaluation/plan.json")
    if (
        not assessment["training_only"]
        or assessment["evaluation"] != plan["artifact_sha256"]
        or lock["artifact_sha256"] != plan["lock"]
    ):
        raise ValueError("Changed evaluation or choice lock")
    strict, extra = {}, []
    if phases:
        binding = sealed_read(phases / "plan.json")
        data = sealed_read(phases / "summary.json")
        if (
            binding["lock"] != lock["artifact_sha256"]
            or data["plan"] != binding["artifact_sha256"]
            or not data["diagnostic_only"]
        ):
            raise ValueError("Unrelated diagnostic")
        strict = data["results"]
    panel, sections = [], []
    for task, case in assessment["cases"].items():
        results = case["revised"]
        reviews = [
            f["review"]["revised"]
            for f in case["folds"].values()
            if f["route"] != "abstain"
        ]
        panel.append(
            [
                task,
                f"{results['forecasted']}/{results['expected']}",
                number(results["nmse"]),
                number(results["issued"]["nmse"]),
                case["folds"]["full"]["route"],
                f"{reviews.count('verified')}/{len(reviews)}" if reviews else "—",
                "Pass" if results["passed"] else ", ".join(results["reasons"]),
            ]
        )
        for fold, detail in sorted(
            case["folds"].items(), key=lambda item: item[0] != "full"
        ):
            name = f"{task}/{fold}"
            choice = sealed_read(root / name / "choice.json")
            scores = sealed_read(root / "evaluation" / task / f"{fold}.json")
            if (
                scores["artifact_sha256"] != detail["evaluation"]
                or scores["plan"] != plan["artifact_sha256"]
                or choice["artifact_sha256"] != lock["choices"][name]
            ):
                raise ValueError("Changed evaluation or choice")
            if "audit" in choice:
                if name in strict:
                    extra.append(_strict(name, choice, scores, strict[name]))
                sections.append(_section(name, choice, scores))
    body = (
        "<header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header><h1>When a "
        "correct response hides a wrong one</h1>"
        "<p>The revision looks for opposing changes when weakening a "
        "single input connection. It can reuse one existing delayed "
        "signal. The public specification, original choices and data "
        "splits stay fixed. A better response to a single intervention "
        "cannot establish a causal mechanism.</p>"
        + table(
            [
                "Task",
                "Forecasts",
                "Panel NMSE",
                "Issued only",
                "Full fit",
                "Pathways verified",
                "Decision",
            ],
            panel,
        )
        + (
            "<p>Only complete panels receive a score. The independent pathway "
            "review counts selected models across all fits. The curves below show "
            "fitting events. Overlapping subsets can share an exposure.</p>"
        )
        + "".join(extra)
        + ("<h2>Original locked comparison</h2>" if extra else "")
        + "".join(sections)
    )
    path = root / "REPORT.html"
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width, initial-scale=1"> '
        "<title>Paired intervention errors</title> "
        f"<style>{STYLE}</style><body>{body}</body></html>"
    )
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--phases", type=Path)
    print(render(**vars(cli.parse_args())))
