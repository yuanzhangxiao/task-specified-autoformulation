"""Compare training-only intervention checks on Astra's two T2-easy solutions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import continue_guarded_response as release
from scripts import review_interpreted_routes as review

CASES = ("p00-both", "p01-both")
ARMS = ("directions", "effects", "with-parent/effects")
DOSES = (30, 60, 90, 120, 150)


def _history(folder: Path, source: str, name: str, parent_hash=None) -> list:
    """Verify the chain from restricted inputs to the two-start decision."""
    plan = sealed_read(folder / "plan.json")
    summary = sealed_read(folder / "summary.json")
    record = sealed_read(folder / name / "record.json")
    history = record["history"]
    if (
        plan["source"] != source
        or plan.get("parents") != parent_hash
        or plan["protection"] != folder.name
        or not plan["training_only"]
        or plan["export"]
        or not summary["diagnostic_only"]
        or not (plan["artifact_sha256"] == summary["plan"] == record["plan"])
        or summary["results"][name]["record"] != record["artifact_sha256"]
        or not 1 <= len(history) <= 2
    ):
        raise ValueError("Mismatched training receipts")
    for stage in history:
        if [a["start"] for a in stage["attempts"]] != [0, 1] or release._summarize(
            stage["attempts"]
        ) != stage:
            raise ValueError("Changed two-start decision")
    return history


def _trace(curves: list, key: str) -> dict:
    """Use the recorded times, including the observed peak and recovery sample."""
    events = {r["trajectory_id"]: r for r in curves}
    a, b = events["train_015"], events["train_003"]
    if a["time"] != b["time"] or not {44, 60} <= set(a["time"]):
        raise ValueError("Mismatched intervention times")
    change = np.subtract(a[key]["I"], b[key]["I"])
    return dict(zip(a["time"], change, strict=True))


def _status(a: dict, restricted: dict, agreement: bool) -> str:
    if "report" not in a:
        return "Unavailable"
    if not a["terminal_matches"] and a["shot"]["parameters"] == restricted:
        return "Fallback"
    if a["violations"]:
        return "Rejected"
    if not a["terminal_matches"]:
        return "Nonterminal"
    return "Agreed" if agreement else "Unconfirmed"


def _measure(engine, params: dict, report: dict | None = None) -> dict:
    """Recompute both response measures, keeping the measured pair distinct."""
    result = engine.replay({"parameters": params})
    if not result:
        raise ValueError("Training replay failed")
    fit, replay = result
    audit = release.fit._describe(engine, fit, replay)
    effects = audit["audit"]["features"]["remove_meal_rate_g_per_min"]
    if report and (
        fit != report["fit"]
        or replay["nmse"] != report["nmse"]
        or effects != report["audit"]["features"]["remove_meal_rate_g_per_min"]
    ):
        raise ValueError("Training replay differs")
    doses = {}
    for i, dose in enumerate(DOSES, 1):
        event = effects[f"train_{i:03}"]
        if not np.isclose(event["dose_g"], dose):
            raise ValueError("Changed single-meal schedule")
        doses[dose] = event.get("peak_delta")
    return {
        "nmse": replay["nmse"],
        "curves": replay["curves"],
        "doses": doses,
        "trace": _trace(replay["curves"], "predicted"),
        "per_target": audit["per_target"],
        "effects": effects,
        "response": release.response_shape.assess(audit, replay["curves"])["pairs"][0],
        "gap": audit["grid_gap"],
    }


def _compare(parent: dict, after: dict) -> dict:
    """Report the largest per-target event increases, including improved fits."""
    worst = {}
    for n in parent["per_target"]:
        events = parent["events"]
        key = max(events, key=lambda k: after["events"][k][n] - events[k][n])
        worst[n] = {
            "event": key,
            "before": events[key][n],
            "after": after["events"][key][n],
        }
    return {
        "violations": release.fit_protection.violations(parent, after),
        "worst_increases": worst,
    }


def _retained(before: dict, after: dict) -> float | None:
    """An incomplete removal panel cannot establish a minimum fraction."""
    if (
        not before
        or before.keys() != after.keys()
        or any(r["status"] != "scored" for r in after.values())
    ):
        return None
    return min(r["peak_delta"] / before[k]["peak_delta"] for k, r in after.items())


def _evidence(engine, stage: dict) -> dict:
    """Keep the standard training diagnosis separate from forecast eligibility."""
    if not stage["agreement"]:
        return {"action": "retain_restricted_for_diagnosis", "information": None}
    attempts = [
        a | {"stage": "protected", "calls": a["shot"]["calls"]}
        for a in stage["attempts"]
    ]
    # Inspect the lower training error only after both terminals pass all gates.
    best = min(attempts, key=lambda a: (a["training_nmse"], a["start"]))
    result = release.fit._finish(
        {"attempts": attempts},
        engine,
        best | {"parameters": best["shot"]["parameters"]},
        True,
    )
    return {
        "action": result["decision"]["action"],
        "start": best["start"],
        "feedback": result["feedback"],
        "information": result["information"],
    }


def _zero_gain(engine, attempt: dict) -> dict:
    """Check the incremental training value of each bounded gain without refitting."""
    measurements = {}
    for gain, rule in attempt["direction_bounds"].items():
        params = attempt["shot"]["parameters"]
        target = rule["target"]
        result = engine.replay({"parameters": params | {gain: 0.0}})
        if not result:
            measurements[gain] = {"status": "replay_failed"}
            continue
        _, replay = result
        after = {
            r["trajectory_id"]: release.fit.checks.error([r], engine.scales)[1][target]
            for r in replay["curves"]
        }
        before = attempt["report"]
        measurements[gain] = {
            "status": "diagnostic_only",
            "rule": rule,
            "gain": params[gain],
            "with_gain": before["per_target"][target],
            "without_gain": replay["per_target"][target],
            "loss_increase_on_removal": {
                k: v - before["events"][k][target] for k, v in after.items()
            },
        }
    return measurements


def collect(source: Path, root: Path, joint: Path) -> list[dict]:
    """Keep every stage in the data and mark the final stage for display."""
    panel = sealed_read(source)
    parents = release._parents(joint, source, panel["candidates"])
    results = []
    for name in CASES:
        case = panel["candidates"][name]
        if case["task"] != "t2-easy":
            raise ValueError("Expected the T2-easy training task")
        c, train, spec = release._load(case)
        support = release.fit.analyze_support(c, spec, train)
        engine = release.fit._Engine(c, spec, train, support, 100)
        engine.guarded = True
        restricted = case["fit"]["parameters"]
        engine.set_resolution(case["fit"]["rk4_substeps"])
        baseline = {}
        packet = release.training.intake.public.PUBLIC / case["data"]["release"]
        obs = _trace(case["curves"], "observed")
        if not results:
            results.append({"arm": "observed", "trace": obs, "final": True})
        elif results[0]["trace"] != obs:
            raise ValueError("Inconsistent training observations")
        ref = {"case": name, "arm": "restricted", "final": True}
        results.append(ref | _measure(engine, restricted))
        for arm in ARMS:
            pin = content_hash(parents) if arm.startswith("with-parent/") else None
            history = _history(root / arm, panel["artifact_sha256"], name, pin)
            for stage in history:
                for a in stage["attempts"]:
                    row = {
                        "case": name,
                        "arm": arm,
                        "start": a["start"],
                        "steps": a["steps"],
                        "final": stage is history[-1],
                        "calls": a["shot"]["calls"],
                        "controls_per_call": a["counterfactuals_per_call"],
                        "status": _status(a, restricted, stage["agreement"]),
                        "stop": a["shot"]["stop"],
                        "violations": " | ".join(a["violations"]),
                    }
                    if "report" in a:
                        engine.set_resolution(a["steps"])
                        p = a["shot"]["parameters"]
                        row.update(_measure(engine, p, a["report"]))
                        if row["final"]:
                            row["gain_controls"] = _zero_gain(engine, a)
                        if a["steps"] not in baseline:
                            baseline[a["steps"]] = release._baseline(
                                parents[name], c, train, a["steps"]
                            )
                        row["parent"] = _compare(baseline[a["steps"]], a["report"])
                        row["restricted"] = _compare(a["reference"], a["report"])
                        row["minimum_fraction"] = _retained(
                            a["reference"]["audit"]["features"][
                                "remove_meal_rate_g_per_min"
                            ],
                            row["effects"],
                        )
                        audit = review.audit(packet, c, spec, a["report"]["fit"], train)
                        row["review"] = audit["status"]
                        row["review_details"] = audit
                    results.append(row)
            if pin is not None:
                evidence = _evidence(engine, history[-1])
                for row in results[-2:]:
                    if row["start"] == evidence.get("start", 0):
                        row["diagnostic"] = evidence
    return results


def _write(rows: list[dict], out: Path) -> None:
    """Export all attempts, including failed retries."""
    time = list(rows[0]["trace"])
    with (out / "guarded-effects.csv").open("w", newline="") as f:
        w = csv.writer(f)
        keys = ["case", "arm", "start", "steps", "final", "calls", "status"]
        keys += [
            "stop",
            "violations",
            "nmse",
            "controls_per_call",
            "minimum_fraction",
            "review",
            "gap",
        ]
        w.writerow(
            [
                *keys,
                "parent_violations",
                "waveform_relative_rmse",
                "reversal_min",
                *(f"peak_Gp_{d}g" for d in DOSES),
                *(f"delta_I_{t:g}min" for t in time),
            ]
        )
        for r in rows:
            p = r.get("response")
            w.writerow(
                [
                    *(r.get(k) for k in keys),
                    " | ".join(r.get("parent", {}).get("violations", [])),
                    p["rmse"] / p["rms"] if p else None,
                    p["predicted_reversal_time"] if p else None,
                    *(r.get("doses", {}).get(d) for d in DOSES),
                    *(r.get("trace", {}).get(t) for t in time),
                ]
            )


def _absolute(rows: list[dict], out: Path) -> None:
    """Show common errors hidden when two training curves are subtracted."""
    import matplotlib.pyplot as plt

    confirmed = [
        r
        for r in rows
        if r["arm"] == "with-parent/effects"
        and r["final"]
        and r["status"] == "Agreed"
        and r["review"] == "verified"
    ]
    if not confirmed:
        return
    baseline = [r for r in rows if r["arm"] == "restricted"]
    series = baseline + confirmed
    by_id = [{c["trajectory_id"]: c for c in r["curves"]} for r in series]
    for b in by_id[1:]:
        if b.keys() != by_id[0].keys() or any(
            b[event]["observed"] != ref["observed"] or b[event]["time"] != ref["time"]
            for event, ref in by_id[0].items()
        ):
            raise ValueError("Changed observations in absolute replay")
    with (out / "absolute.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "event",
                "minute",
                "target",
                "observed",
                *[
                    f"{r['case'][:3]}_{r['arm']}_{r.get('start', '')}".rstrip("_")
                    for r in series
                ],
            ]
        )
        for event, ref in by_id[0].items():
            for k, obs in ref["observed"].items():
                for i, t in enumerate(ref["time"]):
                    w.writerow(
                        [
                            event,
                            t,
                            k,
                            obs[i],
                            *(b[event]["predicted"][k][i] for b in by_id),
                        ]
                    )

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))
    fig.subplots_adjust(
        left=0.06, right=0.98, bottom=0.115, top=0.81, wspace=0.29, hspace=0.49
    )
    ink = "#173350"
    fig.text(
        0.02,
        0.925,
        "Where the absolute trajectories still miss",
        size=18,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.02,
        0.875,
        "T2-easy   /   Training only      •      The first two columns show events "
        "without meals or administered insulin. "
        "The last shows the intervention pair.",
        size=11,
        color="#52667a",
    )
    for ax, (event, target, start, end, t) in zip(
        axes.flat,
        [
            ("train_011", "Gp", 0, 20, 1),
            ("train_012", "Gp", 0, 20, 1),
            ("train_003", "I", 240, 300, 285),
            ("train_011", "I", 0, 45, 8),
            ("train_012", "I", 0, 45, 20),
            ("train_015", "I", 240, 300, 288),
        ],
        strict=True,
    ):
        base = by_id[0][event]
        ax.plot(base["time"], base["observed"][target], c=ink, lw=2, label="Observed")
        for i, b in enumerate(by_id):
            old = i < len(baseline)
            ax.plot(
                base["time"],
                b[event]["predicted"][target],
                lw=1.7,
                color="#c25828" if old else "#007c70",
                ls=":" if old else "--",
                label="Restricted"
                if i == 0
                else ("Refitted" if i == len(baseline) else None),
            )
        ax.axvline(t, color="#9cb0be", lw=0.8)
        ax.set_xlim(start, end)
        if target == "Gp":
            ax.set_xticks([0, 1, 5, 10, 15, 20])
        else:
            ax.set_xticks([start, t, end] if not start else [240, 260, t, 300])
        ax.set_xlabel("Time (min)")
        ax.set_ylabel(
            "Glucose mass (mg/kg)" if target == "Gp" else "Plasma insulin (pmol/L)"
        )
        ax.set_title(
            event + (" · glucose" if target == "Gp" else " · insulin"),
            loc="left",
            color=ink,
            weight="bold",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e7ee")
        ax.set_axisbelow(True)
        visible = (np.array(base["time"]) >= start) & (np.array(base["time"]) <= end)
        traces = [
            base["observed"][target],
            *(b[event]["predicted"][target] for b in by_id),
        ]
        y = np.array(traces)[:, visible]
        pad = (y.max() - y.min()) * 0.12
        ax.set_ylim(y.min() - pad, y.max() + pad)
    axes[1, 0].legend(frameon=False, fontsize=9)
    fig.text(
        0.02,
        0.036,
        f"Refitted curves show all {len(confirmed)} verified starts "
        "with both references protected. Similar predictions overlap. "
        "Lines mark minute 1 for glucose and observed insulin extrema.",
        color="#52667a",
        size=10,
    )
    fig.savefig(out / "absolute.png", dpi=150)
    fig.savefig(out / "absolute.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def render(rows: list[dict], out: Path) -> None:
    """Plot final attempts next to their replayed metrics and disposition."""
    import matplotlib.pyplot as plt

    out.mkdir(exist_ok=True, parents=True)
    release.sealed_write(
        out / "checks.json",
        {
            "training_only": True,
            "rows": [
                {k: v for k, v in r.items() if k not in {"trace", "doses", "curves"}}
                for r in rows
            ],
        },
    )
    _write(rows, out)
    _absolute(rows, out)
    ink, muted = "#173350", "#52667a"
    styles = {
        "observed": ("Observed", ink, "-"),
        "restricted": ("Restricted", "#5c63a6", ":"),
        "directions": ("Sign only", "#c25828", "--"),
        "effects": ("Sign + effect", "#007c70", (0, (5, 2, 1, 2))),
        "with-parent/effects": ("Parent cap", "#0b5996", "-."),
    }
    fig, (pulse, dose, table) = plt.subplots(
        1, 3, figsize=(16.8, 6.3), width_ratios=[1, 1, 1.8]
    )
    fig.subplots_adjust(left=0.048, right=0.99, bottom=0.22, top=0.74, wspace=0.28)
    heading = "Preserving two responses during refitting"
    sub = (
        "T2-easy   /   Training only      •      Insulin compares events 015 and 003. "
        "Glucose compares each event with its meal removed and all other "
        "supplied signals fixed."
    )
    fig.text(0.018, 0.905, heading, color=ink, size=19, weight="bold")
    fig.text(0.018, 0.836, sub, color=muted, size=11)
    titles = ("Insulin difference", "Peak glucose difference", "Final checkpoints")
    for ax, title in zip((pulse, dose, table), titles, strict=True):
        ax.set_title(title, loc="left", fontsize=12, pad=11, weight="bold", color=ink)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e1e7ee")
        ax.set_axisbelow(True)
    pulse.set(xlim=(25, 110), xlabel="Time (min)", ylabel="ΔI (pmol/L)")
    for t in (44, 60):
        pulse.axvline(t, color="#9cb0be", lw=0.9)
    pulse.set_xticks([30, 44, 60, 80, 100])
    dose.set(xlabel="Single meal (g)", ylabel="Peak ΔGp (mg/kg)", xticks=DOSES)
    dose.axhline(0, color=muted, lw=0.7)
    table.set_axis_off()

    def line(y, values, color, weight="normal"):
        for x, v in zip((0, 0.378, 0.49, 0.60, 0.75, 0.98), values, strict=True):
            align = "left" if x == 0 else "right"
            table.text(x, y, v, color=color, weight=weight, fontsize=9.4, ha=align)

    def fmt(value, spec):
        return format(value, spec) if value is not None else "—"

    header = ("Fit · start", "NMSE", "ΔI 44", "ΔI 60", "ΔGp 150 g", "Checks")
    line(0.95, header, ink, "bold")
    for j, r in enumerate(v for v in rows if v["final"]):
        label, color, ls = styles[r["arm"]]
        h, d = r.get("trace", {}), r.get("doses", {})
        if h:
            pulse.plot(
                *zip(*h.items(), strict=True), c=color, ls=ls, lw=1.8, label=label
            )
        if d:
            dose.plot(DOSES, list(d.values()), c=color, ls=ls, lw=1.7, marker="o", ms=4)
        short = r.get("case", "")[:3]
        name = (short + " " + label).strip()
        if "start" in r:
            name += f" · {r['start']}"
        outcome = r.get("status", "—")
        if outcome == "Agreed" and r["parent"]["violations"]:
            outcome = "Parent loss"
        elif outcome == "Agreed" and r["review"] != "verified":
            outcome = "Review open"
        line(
            0.89 - j * 0.06,
            (
                name,
                fmt(r.get("nmse"), ".6f"),
                fmt(h.get(44), "+.3f"),
                fmt(h.get(60), "+.3f"),
                fmt(d.get(150), ".3g"),
                outcome,
            ),
            color,
        )
    handles, labels = pulse.get_legend_handles_labels()
    legend = dict(zip(labels, handles, strict=True))
    pulse.legend(legend.values(), legend, frameon=False, fontsize=9)
    fig.text(
        0.018,
        0.088,
        "Sign + effect protects the restricted meal response. Parent cap also "
        "limits error growth from the original fit. Parent loss indicates a "
        "failed parent check.",
        color=muted,
        size=10,
    )
    note = (
        "Similar curves overlap. Agreement refers to two numerical "
        "terminations on training data. All results are diagnostic."
    )
    if any(r.get("status") == "Fallback" and r["final"] for r in rows):
        note += " A fallback retains the restricted fit."
    fig.text(0.018, 0.045, note, color=muted, size=10)
    fig.savefig(out / "guarded-effects.png", dpi=150)
    fig.savefig(out / "guarded-effects.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "joint", "out"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    render(collect(args.source, args.root, args.joint), args.out)
