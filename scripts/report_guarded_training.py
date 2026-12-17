"""Reproduce the December 17 training diagnostics from verified checkpoints."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain as domain
from scripts import audit_response_replay
from scripts import continue_guarded_response as release
from scripts import guarded_response as probe
from scripts import run_integrated_training as training


def resolutions(root: Path):
    """Replay the three open refits without changing their dispositions."""
    base = root / "fresh/t2-easy"
    decision = sealed_read(base / "decision.json")
    _, rows, data = training._input("t2-easy", [])
    if data != sealed_read(base / "plan.json")["input"]:
        raise ValueError("Training data changed")
    c = sealed_read(base / "intake.json")["contract"]
    results = {}
    limits = {}
    for branch in decision["branches"]:
        menu = sealed_read(base / "menus" / (branch["parent"]["id"] + ".json"))[
            "result"
        ]
        for trial, option in zip(branch["trials"], menu["proposals"], strict=True):
            name, spec = trial["id"], option["spec"]
            if content_hash(spec) != trial["spec_sha256"]:
                raise ValueError("Graph changed")
            e = probe._engine(c, spec, rows, 100, 2)
            for stage, key in (
                ("fits", "original_sha256"),
                ("recovery", "recovery_sha256"),
            ):
                receipt = sealed_read(base / stage / f"{name}.json")["result"]
                if content_hash(receipt) != trial[key]:
                    raise ValueError("Fit receipt changed")
                if stage == "recovery":
                    receipt = receipt["declined_result"]
                results[f"{name}/{stage}"] = [
                    audit_response_replay._inspect(e, menu["comparison"], x)
                    for x in receipt["attempts"]
                ]
                for attempt, audit in zip(
                    receipt["attempts"], results[f"{name}/{stage}"], strict=True
                ):
                    grid = audit["grids"][-1]
                    if grid["reasons"] or grid["remaining"]:
                        continue
                    e.set_resolution(grid["steps"])
                    p = attempt["parameters"]
                    before = release._check(e, spec["formula"]["parameters"])
                    after = release._check(e, p)
                    limits[f"{name}/{stage}/{attempt['start']}"] = {
                        "terminal": attempt["terminal_matches"],
                        "steps": grid["steps"],
                        "interval": release.guarded_fit.check(e, p),
                        "reference_nmse": before["per_target"],
                        "trial_nmse": after["per_target"],
                        "losses": release._losses(before, after),
                    }
    sealed_write(
        root / "preservation.json",
        {
            "source": decision["artifact_sha256"],
            "comparisons": limits,
        },
    )
    return sealed_write(
        root / "resolution.json",
        {
            "source": decision["artifact_sha256"],
            "training_only": True,
            "results": results,
        },
    )


def _read(root, probes):
    """Read the two response probes. Keep the unexposed observed levels separate."""
    path = probes / "p01"
    summary = sealed_read(path / "summary.json")
    menu = sealed_read(path / "menu.json")["result"]
    if summary["menu"] != content_hash(menu):
        raise ValueError("Different menu")
    pair = menu["comparison"]
    _, rows, _ = training._input("t2-easy", [])
    c = sealed_read(root / "fresh/t2-easy/intake.json")["contract"]
    if menu != sealed_read(root / "fresh/t2-easy/menus/p01.json")["result"]:
        raise ValueError("Saved and fresh response probes differ")
    values = {}
    for o in menu["proposals"]:
        e = probe._engine(c, o["spec"], rows, 100, 8)
        p = o["spec"]["formula"]["parameters"]
        out = e.replay({"parameters": p})[1]["curves"]
        x = {r["trajectory_id"]: r for r in out}
        on, off = x[pair["on"]], x[pair["off"]]
        t = on["time"]
        for k, label in (("observed", "observed"), ("predicted", o["name"])):
            values[label] = np.subtract(on[k][pair["target"]], off[k][pair["target"]])
        r = "same" if o["name"] == "refit" else "split"
        if not any(
            a["shot"]["parameters"] == p
            and a["replays"][-1]["shape"]["predicted"]
            == values[o["name"]][list(t).index(pair["peak_time"])]
            for a in menu["arms"][r]["starts"]
        ):
            raise ValueError("Pulse changed on replay")
    return np.asarray(t), values


def _difference(curves):
    by_id = {r["trajectory_id"]: r for r in curves}
    return np.subtract(
        by_id["train_015"]["predicted"]["I"], by_id["train_003"]["predicted"]["I"]
    )


def _restore(record, attempt):
    """Restore only gains that reversed a public direction. Do not optimize."""
    s = record["spec"]
    c, rows, warm = release._load(record)
    trial = attempt["report"]
    pair = trial["response_shape"]["pairs"][0]
    block = probe.control.coordinates(
        s["formula"], pair["driver"], pair["target"], c["directions"]
    )
    params = trial["fit"]["parameters"]
    original = record["fit"]["parameters"]
    changes = {
        n: original[n]
        for n, sign in block["orientation"].items()
        if sign * params[n] <= 0 < sign * original[n]
    }
    e = probe._engine(c, warm, rows, 100, attempt["steps"])
    # Recompute both reports in temporal order. The stored JSON sorts phase
    # names alphabetically, while the solver visits them chronologically.
    reference = release._check(e, original)
    if reference != attempt["reference"]:
        raise ValueError("Restricted reference changed on replay")
    fixed = params | changes
    report = release._check(e, fixed)
    if not report:
        return {"status": "failed replay"}
    return {
        "status": "diagnostic_only",
        "before": {n: params[n] for n in changes},
        "restored": changes,
        "nmse": report["nmse"],
        "reasons": report["reasons"],
        "violations": release._losses(reference, report),
        "domain": release.guarded_fit.check(e, fixed),
        "shape": report["response_shape"],
    }


def _comparison(astra: Path, root: Path):
    panel = sealed_read(astra / "diagnostics/t2-easy.json")
    traces = sealed_read(astra / "diagnostics/resolution-traces/summary.json")
    choice = sealed_read(astra / "t2-easy/full/choice.json")
    case = panel["candidates"]["p00-both"]
    if case["origin"] != choice["artifact_sha256"]:
        raise ValueError("Restricted model changed")
    # Fixed start 0 of the original retry, also reported by Astra.
    old = traces["results"]["t2-easy/full/recovery-0"]["grids"][-1]["trace"]
    folder = root / "continuation"
    key = sealed_read(folder / "plan.json")
    summary = sealed_read(folder / "summary.json")
    correction = sealed_read(folder / "p00-both/record.json")
    if (
        key["source"] != panel["artifact_sha256"]
        or key["artifact_sha256"] != correction["plan"]
        or summary["results"]["p00-both"]["record"] != correction["artifact_sha256"]
    ):
        raise ValueError("Wrong response run")
    controls = {}
    for name, receipt in summary["results"].items():
        run = sealed_read(folder / name / "record.json")
        if (
            run["artifact_sha256"] != receipt["record"]
            or run["plan"] != summary["plan"]
        ):
            raise ValueError("Changed confirmation record")
        # Fixed perturbed start, first resolution, for every supplied model.
        attempt = run["history"][0]["attempts"][1]
        controls[name] = _restore(panel["candidates"][name], attempt)
    sealed_write(
        root / "orientation.json",
        {"source": summary["artifact_sha256"], "controls": controls},
    )
    c, rows, s = release._load(case)
    curves = {"restricted": _difference(case["curves"])}
    for stage, block in enumerate(correction["history"]):
        for attempt in block["attempts"]:
            if "report" not in attempt:
                continue
            e = probe._engine(c, s, rows, 100, attempt["steps"])
            fit, check = e.replay({"parameters": attempt["shot"]["parameters"]})
            if (
                fit != attempt["report"]["fit"]
                or check["nmse"] != attempt["training_nmse"]
            ):
                raise ValueError("Continuation changed on replay")
            curves[f"stage_{stage}_start_{attempt['start']}"] = _difference(
                check["curves"]
            )
    return curves, old


def _interior(root):
    base = root / "fresh/t2-hard"
    _, train, data = training._input("t2-hard", [])
    fit = sealed_read(base / "fits/p00.json")["result"]
    spec = sealed_read(base / "roster.json")["result"]["candidates"][0]
    decision = sealed_read(base / "decision.json")
    if (
        content_hash(fit) != decision["branches"][0]["parent"]["original_sha256"]
        or content_hash(spec) != decision["branches"][0]["parent"]["spec_sha256"]
        or sealed_read(base / "plan.json")["input"] != data
    ):
        raise ValueError("Changed domain run")
    (after,) = [
        r for r in fit["attempts"] if r["stage"] == "protected" and r["start"] == 1
    ]
    (before,) = after["domain_exchanges"]
    (row,) = [r for r in solver._rows(train, "train") if r.trajectory_id == "train_005"]
    grid = np.unique(
        np.r_[domain._grid(row.time, 16), domain._grid(row.time[6:9], 1024)]
    )
    model = solver._Rollout(spec["graph"], spec["formula"], ["I"], 2)
    curves = {}
    for label, r in (("before", before), ("after", after)):
        y = domain._replay(model, row, r["parameters"], grid)[0]
        low = next(x["minimum"] for x in r["interval"]["minimum"] if x["target"] == "I")
        if abs(low - y.min()) > 1e-5:
            raise ValueError("Changed within-interval minimum")
        curves[label] = y
    return grid, curves


def _write(path, t, columns):
    with path.open("w") as f:
        w = csv.writer(f)
        w.writerow(["time_min", *columns])
        w.writerows(zip(t, *columns.values(), strict=True))


def render(root: Path, astra: Path, probes: Path):
    """Draw two different training contrasts and a within-sample domain check."""
    import matplotlib.pyplot as plt

    resolutions(root)
    t, signals = _read(root, probes)
    curves, old = _comparison(astra, root)
    grid, hard = _interior(root)
    mask = t >= old["time"][0]
    if not np.array_equal(t[mask], old["time"]) or not np.array_equal(
        signals["observed"][mask], old["observed"]
    ):
        raise ValueError("Old training trace differs")
    _write(
        root / "pulse.csv",
        t[mask],
        {k: x[mask] for k, x in (signals | curves).items()}
        | {"unrestricted": old["predicted"]},
    )
    _write(root / "interior.csv", grid, hard)

    ink, green, orange, blue, gray = (
        "#152f48",
        "#00796b",
        "#c1592e",
        "#5067aa",
        "#516677",
    )
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#a2b2bf",
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(15.2, 5.25), gridspec_kw={"width_ratios": [1.18, 1.18, 1]}
    )
    fig.subplots_adjust(left=0.055, right=0.988, bottom=0.196, top=0.748, wspace=0.268)
    fig.text(
        0.026,
        0.91,
        "When the mean error hides a response failure",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.026,
        0.84,
        "Training only    /    A and B show the insulin difference "
        "between events 015 and 003. Shading marks the infusion. "
        "C shows event 005.",
        color=gray,
        fontsize=11,
    )
    for ax, title in zip(
        (a, b, c),
        (
            "A   Fit the pulse timing",
            "B   Protect the recovery",
            "C   Check between samples",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=11, weight="bold")
        ax.grid(axis="y", color="#e0e6ea", lw=0.8)
        ax.set_xlabel("Time (min)")
        ax.axhline(0, color=gray, lw=0.75)
    for ax in a, b:
        ax.set(xlim=(20, 150), ylabel="Insulin difference (pmol/L)")
        ax.axvspan(30, 44, color="#e8eef4", lw=0)
        ax.plot(t, signals["observed"], lw=2.8, c=ink, label="Observed")
    a.plot(t, signals["refit"], c=orange, lw=2, ls="--", label="Refitted gains")
    a.plot(t, signals["separate_rate"], c=green, lw=2, label="Separate decay rate")
    a.set_ylim(-6, 19)
    for y, col in (
        (signals["observed"][44], ink),
        (signals["refit"][44], orange),
        (signals["separate_rate"][44], green),
    ):
        a.scatter(44, y, color=col, zorder=5, s=26)
        a.annotate(
            f"{y:.2f}",
            (44, y),
            xytext=(8, 3),
            textcoords="offset points",
            color=col,
            weight="bold",
            fontsize=9,
        )
    b.plot(
        old["time"],
        old["predicted"],
        color=orange,
        lw=1.8,
        ls="--",
        label="Earlier full refit",
    )
    b.plot(t, curves["restricted"], color=blue, lw=2, label="Restricted fit")
    b.plot(
        t,
        curves["stage_0_start_0"],
        color=green,
        lw=2,
        ls=(0, (4, 2)),
        label="Protected trial (rejected)",
    )
    b.set_ylim(-18, 25)
    c.axhspan(-0.4, 0, color="#fff0ea", lw=0)
    for key, legend, col in (
        ("before", "Before correction", orange),
        ("after", "After correction", green),
    ):
        y = hard[key]
        c.plot(grid, y, color=col, lw=2.2, label=legend)
        k = y.argmin()
        c.scatter(grid[k], y[k], s=28, color=col, zorder=3)
        c.annotate(
            f"{y[k]:+.4f}",
            (grid[k], y[k]),
            xytext=(0, 14),
            ha="center",
            textcoords="offset points",
            color=col,
            weight="bold",
        )
    c.axvline(7, color=gray, ls=":", lw=1)
    c.set(xlim=(6.25, 7.22), ylim=(-0.4, 1.32), ylabel="Insulin (pmol/L)")
    for ax in a, b, c:
        ax.legend(
            loc="upper right",
            fontsize=8.8,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.91,
        )
    fig.text(
        0.026,
        0.045,
        "A   T2-easy p01, restricted fits.    "
        "     B   T2-easy p00, immediate and filtered inputs, start 0.    "
        "     C   T2-hard p00, second protected start.",
        color=gray,
        fontsize=10,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / f"guarded-training.{ext}", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "astra", "probes"):
        cli.add_argument("--" + flag, type=Path, required=True)
    args = cli.parse_args()
    render(args.root, args.astra, args.probes)
