"""Build a portable training report from the two completed nonlinear comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, INK, RUST, image


def read(root: Path, key: str) -> tuple[dict, dict]:
    """Fail closed on a foreign campaign or accidental use of another split."""
    plan, data = (sealed_read(root / f"{k}.json") for k in ("plan", "results"))
    if (
        plan["training_only"] is not True
        or data["plan"] != plan["artifact_sha256"]
        or not data[key]
    ):
        raise ValueError("Missing or mismatched training experiment")
    return plan, data


def paired(plan: dict, data: dict, times: dict) -> list[dict]:
    """Average the two orders before summing over distinct fitting problems."""
    cases = data["cases"]
    ids = {o for t in plan["data"].values() for _, _, o in t["cases"]}
    if (
        times["results"] != data["artifact_sha256"]
        or len(ids) != len(cases)
        or ids != {r["objective"] for r in cases}
    ):
        raise ValueError("Incomplete or mismatched comparison")
    rows = []
    for size in plan["divisions"]:
        key = str(size)
        cpu, wall = [], []
        skipped, total = 0, 0
        for r, t in zip(cases, times["cases"], strict=True):
            g, seq = r["grid"][key], t[key]
            if (
                len(seq) != plan["repeats"]
                or g["full"]["profiles"] != (size + 1) ** 2
                or g["full"]["profiles"] - g["screen"]["profiles"] != g["skipped"]
                or any(
                    g["full"][k] != g["screen"][k]
                    for k in ("loss", "gain", "log2_k", "log2_rate")
                )
            ):
                raise ValueError("Invalid exhaustive comparison")
            skipped += g["skipped"]
            total += g["full"]["profiles"]
            for arr, name in ((cpu, "cpu"), (wall, "elapsed")):
                arr.append([mean(u[m][name] for u in seq) for m in ("full", "screen")])
        rows.append(
            {
                "side": size + 1,
                "total": total,
                "skipped": skipped,
                "faster": sum(a > b for a, b in cpu),
                "cpu": np.sum(cpu, axis=0),
                "wall": np.sum(wall, axis=0),
            }
        )
    return rows


def plot(rows: list[dict], cases: list[dict], tolerance: float) -> Figure:
    """Show the cost crossover and the remaining gap throughout refinement."""
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    a, b = fig.subplots(1, 2)
    x = np.arange(len(rows))
    for i, (name, color) in enumerate([("Exhaustive", INK), ("Screened", GREEN)]):
        bars = a.bar(
            x + (i - 0.5) * 0.36,
            [r["cpu"][i] for r in rows],
            0.35,
            color=color,
            label=name,
        )
        a.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    a.set_xticks(x, [f"{r['side']} \u00d7 {r['side']}" for r in rows])
    a.set_ylim(0, a.get_ylim()[1] * 1.12)
    a.set_ylabel("CPU seconds across distinct problems")
    a.set_title("When does screening save time?", loc="left", color=INK)
    for case in cases:
        n, lower, upper = np.array(case["continuous"]["trace"]).T
        b.plot(n, np.maximum(upper - lower, 1e-12), color=GREEN, alpha=0.3, lw=1.15)
    b.axhline(tolerance, color=RUST, ls="--", label=f"Tolerance {tolerance:g}")
    b.set(
        xscale="log",
        yscale="log",
        xlabel="Parameter regions evaluated",
        ylabel="Remaining NMSE gap",
    )
    b.set_title("How tight is the continuous bound?", loc="left", color=INK)
    for ax in [a, b]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            frameon=False, fontsize=9, loc="upper left" if ax is a else "lower left"
        )
    return fig


def competitions(plan: dict, cases: list[dict]) -> list[dict]:
    """Replay an early exit using only the local fits and the trace so far."""
    by_id = {r["objective"]: r for r in cases}
    groups = {}
    for task, row in plan["data"].items():
        for target in sorted({y for _, y, _ in row["cases"]}):
            names = {k: u for u, y, k in row["cases"] if y == target}
            group = tuple(sorted(names))
            if len(group) < 2 or group in groups:
                continue
            winner = min(group, key=lambda k: by_id[k]["local"]["loss"])
            threshold = by_id[winner]["local"]["loss"]
            cost, full, excluded = 0, 0, 0
            for k in group:
                fit = by_id[k]["continuous"]
                full += fit["cells"]
                for count, lower, _ in fit["trace"]:
                    if lower > threshold + 1e-9:
                        cost += count
                        excluded += 1
                        break
                else:
                    cost += fit["cells"]
            groups[group] = {
                "task": task,
                "target": target,
                "winner": names[winner] if excluded == len(group) - 1 else "Unresolved",
                "count": len(group),
                "excluded": excluded,
                "full": full,
                "cost": cost,
            }
    return list(groups.values())


def ranking(plan: dict, cases: list[dict]) -> str:
    groups = competitions(plan, cases)
    if not groups:
        return ""
    unique = sum(g["excluded"] == g["count"] - 1 for g in groups)
    return (
        f"""
<h2>Can we stop investigating a competing driver?</h2>
<p>Within each target we compared the distinct single-driver fits. We kept the
best local loss as a fixed cutoff, and replayed each continuous search until its
lower bound strictly exceeded the cutoff or its original run ended. This identified
a unique winning <em>numerical response</em> in {unique}/{len(groups)} distinct
competitions. The result is conditional on this equation and the supplied signals.
It cannot establish causality or exclude multi-input equations.</p>
<p>The replay used {sum(g["cost"] for g in groups):,} region evaluations
versus {sum(g["full"] for g in groups):,} for full precision across competitors.
This is a retrospective work count. Each competition is charged independently,
so repeated members of different groups count again. Identical sets count once.</p>
<details><summary>Competitions with at least two distinct responses</summary>"""
        + table(
            [
                "First task",
                "Target",
                "Best driver",
                "Drivers",
                "Excluded",
                "Full",
                "Replay",
            ],
            [list(r.values()) for r in groups],
        )
        + "</details>"
    )


def regions(plan: dict, folds: dict) -> str:
    """Distinguish conditional exclusions from unrestricted fit omissions."""
    active = [
        (key.split("/")[0], f["start"], v)
        for key, f in folds.items()
        for v in f.get("variants", [])
    ]
    if (
        not active
        or plan["scope"] != "bounded_sensitivity_only"
        or plan["prefix"] is not None
    ):
        raise ValueError("Expected full-horizon local sensitivity study")
    rows = []
    for i, rad in enumerate(plan["radii"]):
        records = [(name, start, v, v["boxes"][i]) for name, start, v in active]
        if any(b["radius"] != rad for _, _, _, b in records):
            raise ValueError("Wrong parameter region")
        eligible = [
            k
            for k, start, v, b in records
            if b["trace"][-1] > start + 1e-9 >= v["global_floor"]
        ]
        entries = [b for _, _, _, b in records]
        rows.append(
            [
                rad,
                sum(b["contains_retained"] for b in entries),
                sum(b["unbounded_samples"] > 0 for b in entries),
                sum(b["trace"][-1] > 0 for b in entries),
                sum(b["trace"][-1] > b["trace"][0] + 1e-9 for b in entries),
                len(eligible),
                ", ".join(sorted(set(eligible))) or "—",
            ]
        )
    used = sum(bool(f.get("variants")) for f in folds.values())
    probes = [b for _, _, v in active for b in v["boxes"]]
    old = sum(v["global_floor"] > start + 1e-9 for _, start, v in active)
    return (
        f"""
<h2>Can this skip a joint recovery?</h2>
<p>We tested {len(active)} archived variants in {used} of {len(folds)} training folds.
The other folds had no candidates. The existing global bounds already exclude {old}
from winning the lowest loss. The new interval calculation gives <b>zero additional
whole-fit exclusions</b> because recovery allows unbounded coefficients.</p>
<p>Each row below tests a separate local search. For each free parameter with starting
value p, the permitted change is at most the radius times max(|p|, 0.01).
We propagate the box through RK4 and score the distance of observations
from possible forecasts. After at most {plan["cells"]} region evaluations, an additional
local exclusion means this entire region cannot beat the best start in that fold.</p>"""
        + table(
            [
                "Radius",
                "Contains retained fit",
                "Any unbounded outputs",
                "Positive bound",
                "Tighter after splits",
                "Additional local exclusions",
                "Where",
            ],
            rows,
        )
        + f"""<p>Widening intervals frequently lose information over long rollouts.
An unbounded sample contributes zero to the lower bound. We checked
{sum(b["probes"] for b in probes):,} successful point rollouts, including starts,
retained fits inside their regions and interior probes. No violation was observed.
{sum(b["additional_failed"] for b in probes)} additional interior probes failed
numerically and provide no evidence. Counts across radii overlap.</p>"""
    )


def render(root: Path) -> str:
    plan, data = read(root / "transfer", "cases")
    times = sealed_read(root / "transfer" / "timing.json")
    rows = paired(plan, data, times)
    joint, fits = read(root / "joint", "folds")
    cases, ts = data["cases"], times["cases"]
    n = len(cases)
    tol = plan["absolute_tolerance"]
    hits = sum(c["continuous"]["met"] for c in cases)
    local = sum(c["local"]["loss"] <= c["continuous"]["lower"] + tol for c in cases)
    fig = plot(rows, cases, tol)
    fig.savefig(root / "performance.png", dpi=145)
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bounding nonlinear fits</title><style>{STYLE}</style>
<header>PHASE C · TRAINING ONLY</header><h1>Bounding nonlinear fits</h1>
<p>We tested every varying supplied driver against every varying target in
{len(plan["data"])} public tasks. The
{sum(len(t["cases"]) for t in plan["data"].values())}
pairs gave <b>{n} distinct normalized problems</b>. Identical arrays count once.
The experiment measures optimization error and cost. It does not measure prediction
on new data or whether a mechanism is scientifically adequate.</p>
<p>Each fit uses a single saturating response with a memory. With normalized time and
input x, dz/dt = r(x - z), z(0) = 0 and ŷ = y(0) + s a z/(K + z).
The gain a is solved exactly at each rate and saturation pair. The target scale s
is its pooled training standard deviation. We use all post-initial samples.</p>
<figure>{image(fig, "Grid CPU times and continuous gap by region count")}
<figcaption>Each line tracks a distinct continuous search at recorded checkpoints.
Both axes on the right use logarithmic scales.</figcaption></figure>
<h2>Same grid, same solution</h2>
<p>We timed both orders with fresh caches and averaged
the {plan["repeats"]} repetitions.
Timing includes the bound calculation and excludes the independent audit. We checked
every discarded rectangle against exhaustive scores. All results agreed.</p>"""
    report += table(
        [
            "Grid",
            "Gain fits",
            "Skipped",
            "Share",
            "CPU s, full → screened",
            "Wall s, full → screened",
            "CPU speedup",
            "Faster cases",
        ],
        [
            [
                f"{r['side']}²",
                f"{r['total']:,}",
                f"{r['skipped']:,}",
                f"{r['skipped'] / r['total']:.1%}",
                *[" → ".join(f"{v:.2f}" for v in r[k]) for k in ["cpu", "wall"]],
                f"{r['cpu'][0] / r['cpu'][1]:.2f}\u00d7",
                f"{r['faster']}/{n}",
            ]
            for r in rows
        ],
    )
    report += f"""<h2>Continuous optimum in the declared range</h2>
<p>We searched rates from 1/4 to 128 and half-saturations from 1/64 to 4.
The difference between a feasible loss and the lowest remaining lower bound was
at most {tol:g} in <b>{hits}/{n}</b> searches, with a limit of {plan["max_cells"]:,}
regions. This took {sum(t["continuous"]["cpu"] for t in ts):.2f} CPU seconds.
The tolerance measures possible improvement within this family. A poor fit can
still have a very small gap.</p>
<p>A single L-BFGS-B start at the log midpoint took
{sum(t["local"]["cpu"] for t in ts):.3f}
CPU seconds overall. Using the independent continuous lower bounds, {local}/{n}
of those local solutions were also within tolerance. Local fitting alone provides
no such guarantee. Use it first when finding a candidate is the priority.</p>
<details><summary>All distinct fits, shown under their first occurrence</summary>"""
    report += table(
        [
            "Task",
            "Driver",
            "Target",
            "Lower NMSE",
            "Feasible NMSE",
            "Gap",
            "Local NMSE",
            "Regions",
        ],
        [
            [
                r["task"],
                r["driver"],
                r["target"],
                *[f"{c[k]:.7f}" for k in ("lower", "loss", "gap")],
                f"{r['local']['loss']:.7f}",
                c["cells"],
            ]
            for r in cases
            for c in [r["continuous"]]
        ],
    )
    report += "</details>" + ranking(plan, cases) + regions(joint, fits["folds"])
    return (
        report
        + """<h2>Scope of the guarantee</h2><p>The single response uses the
analytic convolution for linearly interpolated inputs. Joint boxes enclose the
specified discrete RK4 solver. Both proofs use real arithmetic. The implementation
adds numerical margins and audit checks. It does not certify machine rounding or
the continuous integration error of RK4.</p></html>"""
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    root = cli.parse_args().root
    (root / "REPORT.html").write_text(render(root))
