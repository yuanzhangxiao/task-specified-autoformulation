"""Render a retrospective training replay of the staged T2 pathway equations."""

from __future__ import annotations

import argparse
import base64
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_bounded_rehearsal import COLORS, STYLE, TARGETS, link
from scripts.report_t2_meal_revision_policy import _table

MEAL = "meal_rate_g_per_min"
INSULIN = "insulin_pmol_per_kg_min"
BRIDGE = "staged-shape-bridge"


def schedules(events: dict, inputs: dict) -> list[tuple[str, str]]:
    """Choose four distinct whole events by dose alone with ID as the tie-break."""
    groups = {"quiet": [], "meal": [], "combined": []}
    if set(events) != set(inputs):
        raise ValueError("Input and forecast event rosters differ")
    for event, row in sorted(events.items()):
        t = np.asarray(row["time"])
        signals = [np.asarray(inputs[event][k], dtype=float) for k in (MEAL, INSULIN)]
        if (
            not event.startswith("train_")
            or t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or any(
                v.shape != t.shape or not np.isfinite(v).all() or min(v) < 0
                for v in signals
            )
        ):
            raise ValueError("Expected increasing training grids and nonnegative rates")
        dose, administered = [float(np.trapezoid(x, t)) for x in signals]
        if dose == 0 and administered == 0:
            groups["quiet"].append((event, dose))
        if dose > 0:
            groups["combined" if administered else "meal"].append((event, dose))
    result = []
    if groups["quiet"]:
        result.append((groups["quiet"][0][0], "No meal or insulin input"))
    if meals := groups["meal"]:
        median = np.median([v for _, v in meals])
        medium = min(meals, key=lambda p: (abs(p[1] - median), p[0]))
        large = min(meals, key=lambda p: (-p[1], p[0]))
        result.append((medium[0], f"{medium[1]:g} g meal"))
        if medium[0] != large[0]:
            result.append((large[0], f"{large[1]:g} g meal"))
    if groups["combined"]:
        event, dose = groups["combined"][0]
        result.append((event, f"{dose:g} g meal + insulin input"))
    return result


def _figure(
    root: Path, samples: list, signals: dict, curves: dict, labels: dict
) -> str:
    """Plot observed and fitted targets; shade the nonzero meal interval."""
    fig = Figure(figsize=(3.2 * len(samples) + 0.8, 6.6), layout="constrained")
    axes = fig.subplots(3, len(samples), sharex="col", sharey="row", squeeze=False)
    reference = next(iter(curves.values()))
    legend = {}
    for j, (event, label) in enumerate(samples):
        record = reference[event]
        t = np.asarray(record["time"])
        meal = np.asarray(signals[event][MEAL])
        for i, target in enumerate(("Gp", "I", "U")):
            ax = axes[i, j]
            low = (meal[:-1] > 0) | (meal[1:] > 0)
            limits = np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2)
            for left, right in limits:
                ax.axvspan(t[left], t[right], color="#d4b55a", alpha=0.22, lw=0)
            (legend["Observed"],) = ax.plot(
                t, record["observed"][target], color="#232931", lw=2.1
            )
            for k, (key, name) in enumerate(labels.items()):
                (legend[name],) = ax.plot(
                    t,
                    curves[key][event]["predicted"][target],
                    color=COLORS[k % len(COLORS)],
                    ls=("--", "-.", ":")[k % 3],
                    lw=1.9,
                )
            if i == 0:
                ax.set_title(f"{event}\n{label}", fontsize=10)
            if i == 2:
                ax.set_xlabel("Time (min)")
            if not j:
                ax.set_ylabel(TARGETS[target])
            ax.grid(axis="y", color="#dae0e3", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        legend.values(), legend, loc="outside upper center", frameon=False, ncols=2
    )
    dest = root / "training-trajectories.png"
    fig.savefig(dest, dpi=145)
    png = base64.b64encode(dest.read_bytes()).decode("ascii")
    return (
        "<figure><img alt='Observed and fitted T2 training curves' "
        f"src='data:image/png;base64,{png}'></figure>"
    )


def _verify_nmse(events: dict, row: dict) -> None:
    """Recompute the displayed training NMSE from every time sample and target."""
    for target, saved in row["per_target_nmse"].items():
        truth = np.concatenate([v["observed"][target] for v in events.values()])
        pred = np.concatenate([v["predicted"][target] for v in events.values()])
        if pred.shape != truth.shape or not np.isfinite([truth, pred]).all():
            raise ValueError("Invalid target curve")
        scale = max(float(truth.std()), 1e-8)
        nmse = np.mean(((truth - pred) / scale) ** 2)
        if not np.isclose(nmse, saved, rtol=1e-8, atol=1e-10):
            raise ValueError(f"Displayed curve NMSE differs for {target}")


def render(root: Path) -> Path:
    """Use only the sealed plan, scores and paired forecasts supplied by the audit."""
    plan, s, c = [
        sealed_read(root / f"{k}.json") for k in ("plan", "summary", "curves")
    ]
    if (
        s["plan"] != plan["artifact_sha256"]
        or c["plan"] != s["plan"]
        or s["curves_sha256"] != c["artifact_sha256"]
        or s["validation_opened"]
        or s["test_opened"]
    ):
        raise ValueError("Expected linked training-only replay artifacts")
    records = {r["id"]: r for r in s["rows"]}
    if set(c["curves"]) != set(s["displayed"]) or any(
        k not in records for k in s["displayed"]
    ):
        raise ValueError("Displayed model roster differs from the sealed curves")
    curves, labels = {}, {}
    for key in s["displayed"]:
        observed = {r["trajectory_id"]: r for r in c["curves"][key]}
        if len(observed) != len(c["curves"][key]) or any(
            not k.startswith("train_") for k in observed
        ):
            raise ValueError("Expected distinct public training trajectories")
        if curves:
            other = next(iter(curves.values()))
            if set(other) != set(observed) or any(
                (v["time"], v["observed"]) != (other[e]["time"], other[e]["observed"])
                for e, v in observed.items()
            ):
                raise ValueError("Models use different training trajectories")
        _verify_nmse(observed, records[key])
        curves[key] = observed
        r = records[key]
        labels[key] = (
            f"December rank {r['rank']}"
            if r["cohort"] == BRIDGE
            else "November signed finalist"
        )
    parts = [
        "<h1>Do the staged T2 models respond in the required directions?</h1>",
        "<p>Both cohorts use the same 16 public training events. The replay holds the "
        "saved parameters fixed. Reused events measure training agreement. "
        "They provide no independent forecast confirmation.</p>",
    ]
    cohort_table = []
    for name, v in s["summaries"].items():
        best = v["best_eligible_and_signed"]
        raw = v["best_fit"]
        cohort_table.append(
            [
                name,
                v["graphs"],
                v["slots"],
                v["prefit_statuses"].get("eligible", 0),
                v["fitted"],
                v["structurally_eligible"],
                v["both_signed_and_structural"],
                v["also_within_training_nmse_reference"],
                f"{raw['training_nmse']:.5f}" if raw else "—",
                f"{best['training_nmse']:.5f}" if best else "—",
            ]
        )
    parts += [
        _table(
            [
                "Cohort",
                "Graphs",
                "Equation slots",
                "Passed pre-fit",
                "Fitted",
                "Passed pre- and post-fit structure",
                "Also passed both directions",
                f"Also training NMSE ≤ {s['training_nmse_reference']:g}",
                "Best fitted NMSE",
                "Best NMSE passing structure and directions",
            ],
            cohort_table,
        ),
        "<p>December used trajectory-informed equations on four selected graphs. "
        "November used a larger matched topology "
        "experiment. A slot can have a saved fit and a "
        "pre-fit conflict in the older experiment. "
        "Such slots are excluded from the joint count.</p>",
    ]
    details, directions = [], []
    for key, label in labels.items():
        r = records[key]
        details.append(
            [
                label,
                r["panel"],
                r["origin"],
                r["seed"],
                f"{r['training_nmse']:.5f}",
                *[f"{r['per_target_nmse'][t]:.5f}" for t in ("Gp", "I", "U")],
            ]
        )
        for f in r["directions"]["findings"]:
            w = f.get("witness") or {}
            raw = w.get("gain")
            directions.append(
                [
                    label,
                    f["id"],
                    f["status"],
                    w.get("derivative_order", "—"),
                    f"{raw:+.6g}" if raw is not None else "—",
                    ", ".join(f.get("assigned_memories", [])) or "—",
                ]
            )
    parts += [
        "<h2>Training fits and local directions</h2>",
        _table(
            ["Model", "Panel", "Origin", "Seed", "Mean NMSE", "Gp", "I", "U"], details
        ),
        _table(
            [
                "Model",
                "Requirement",
                "Local direction verdict",
                "First derivative order",
                "Signed local gain",
                "Assigned memory",
            ],
            directions,
        ),
        "<p>The local gain measures the first change after a small step of the driver, "
        "with the other supplied signals held "
        "fixed. Order zero is an immediate output change. "
        "Order two first changes the second time "
        "derivative. The delayed-insulin check isolates "
        "paths through its assigned memory. A "
        "positive local sign alone gives no lower bound "
        "on the size of the meal response or the accuracy of an entire trajectory.</p>",
    ]
    if curves:
        reference = next(iter(curves.values()))
        samples = schedules(reference, c["inputs"])
        parts += [
            "<h2>Training trajectories</h2>",
            "<p>The panels show the first quiet event, "
            "the median and largest meal-only doses, "
            "and the first combined meal and insulin "
            "event. Ties use event ID. Shading marks meal "
            "ingestion. Every displayed model also "
            "forecast all the other training events.</p>",
            _figure(root, samples, c["inputs"], curves, labels),
        ]
        effects = []
        for key, label in labels.items():
            for event, _ in samples:
                effect = c["meal_effects"][key].get(event)
                if effect and effect["status"] == "scored":
                    effects.append(
                        [
                            label,
                            event,
                            f"{effect['dose_g']:g}",
                            reference[event]["time"][-1],
                            f"{effect['terminal_delta']:+.4f}",
                            f"{effect['peak_abs_delta']:.4f}",
                        ]
                    )
        if effects:
            parts += [
                "<h2>Conditional meal effect over the recorded schedule</h2>",
                "<p>Paired predictions remove the meal "
                "and hold the initial observations and "
                "remaining supplied signals fixed. The "
                "difference is measured in predicted plasma "
                "glucose mass (mg/kg). The benchmark's "
                "supplied physiological signals can themselves "
                "respond to a meal.</p>",
                _table(
                    [
                        "Model",
                        "Training event",
                        "Meal (g)",
                        "End (min)",
                        "Final difference",
                        "Largest absolute difference",
                    ],
                    effects,
                ),
            ]
    parts += ["<h2>Fitted equations</h2>"]
    for key, label in labels.items():
        model = c["models"][key]
        r = records[key]
        equations = []
        for name, expr in model["equations"].items():
            kind = r["target_types"].get(name)
            if name in model["initializers"]:
                kind = "differential"
            lhs = (
                f"d{name}/dt"
                if kind == "differential"
                else name
                if kind == "algebraic"
                else f"RHS({name})"
            )
            equations.append(f"{lhs} = {expr}")
        equations.extend(
            f"{name}(0) = {eq}" for name, eq in model["initializers"].items()
        )
        equations.extend(
            f"{name} = {coef:.9g}" for name, coef in model["parameters"].items()
        )
        parts.append(
            f"<details><summary>{escape(label)} · {escape(key)}</summary><pre>"
            + escape("\n".join(equations))
            + "</pre></details>"
        )
    parts += [
        "<footer>"
        + link("summary.json", "All slot decisions")
        + link("curves.json", "Paired forecasts")
        + link("plan.json", "Registered inputs")
        + "</footer>"
    ]
    out = root / "REPORT.html"
    out.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        "<title>Staged T2 directional replay</title>"
        f"<style>{STYLE}</style><main>" + "".join(parts) + "</main></html>",
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
