"""Show the forecast effect of an upper excursion constraint and rate profiling."""

from __future__ import annotations

import argparse
import os
from html import escape
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.audit_local_rate_selection import paths
from scripts.render_local_endpoint_rates import blocker_report
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_memory_paths import _frames, equation
from scripts.report_witness_nonlinear import _figure
from scripts.run_memory_fraction_search import _hash


def _pct(f):
    return "—" if f is None else f"{100 * f:.4g}%"


def paired_example(old_group: dict, old: dict, new: dict) -> tuple | None:
    """Follow the pre-existing best rates at the first larger requested fraction."""
    best = old_group["best"]
    if best is None:
        return None
    levels = sorted(x for x in old_group["fractions"] if x > best["fraction"])
    if not levels:
        return None
    group, index = best["id"].split("/")[:2]
    n, d = levels[0].as_integer_ratio()
    k = f"{group}/{index}/{n}-{d}"
    before = old.get(k, {})
    lost = [
        e for e, feature in before.get("lost_features", []) if feature == "excursion"
    ]
    return (k, lost, before, new.get(k)) if lost else None


def _comparison(root, reference, name, old_group, group, data, target, unit):
    old = sealed_read(reference / name / "search.json")
    new = sealed_read(root / name / "search.json")
    if (
        new["artifact_sha256"] != group["search"]
        or old["artifact_sha256"] != old_group["search"]
    ):
        raise ValueError("Displayed searches differ from the summary")
    stages = _table(
        [
            "Measure",
            "Range checked after fitting",
            "Upper range enforced during fitting",
        ],
        [
            ["Rate and fraction combinations", old_group["cells"], group["cells"]],
            ["Excluded before fitting", old_group["skipped"], group["skipped"]],
            ["Fresh fits attempted", old_group["fit_count"], group["solve_count"]],
            ["Archived coefficient vectors reused", 0, group["reused_count"]],
            ["Verified fits", old_group["verified"], group["verified"]],
            [
                "Signed fits passing all fitting protections",
                old_group["signed_eligible"],
                group["signed_eligible"],
            ],
            [
                "Best measured fraction protected",
                _pct(old_group["best"]["realized"]) if old_group["best"] else "—",
                _pct(group["best"]["realized"]) if group["best"] else "—",
            ],
        ],
    )
    ex = paired_example(old_group, old["outcomes"], new["outcomes"])
    if ex:
        k, events, before, after = ex
        models = {}
        rows = []
        for folder, label, outcome in (
            (reference, "Previous fit", before),
            (root, "Range-constrained fit", after),
        ):
            if outcome and outcome.get("fit_nmse") is not None:
                fit = sealed_read(folder / name / "fits" / f"{k}.json")["result"]
                models[label] = fit["model"]
                rows.append(
                    [
                        label,
                        number(outcome["fit_nmse"]),
                        _pct(outcome["realized"]),
                        ", ".join(f"{e} {f}" for e, f in outcome["lost_features"])
                        or "All preserved",
                    ]
                )
        stages += "<h3>Same equation, rates and requested reversal</h3>"
        stages += _table(
            ["Coefficients", "Fitting NMSE", "Recovered", "Earlier checks lost"], rows
        )
        frames = _frames(data, events, target, models)
        ranges = []
        for frame in frames:
            obs = float(np.ptp(frame["observed"]))
            tol = paths.prior.fixed.shapes.measure_shape(
                frame["time"], frame["observed"], frame["observed"], group["scale"]
            )["witnesses"]["level_tolerance"]
            ranges.append(
                [
                    frame["id"],
                    number(obs),
                    number(obs + tol),
                    *(number(np.ptp(curve)) for curve in frame["predictions"].values()),
                ]
            )
        stages += _table(
            ["Fitting event", f"Observed range ({unit})", "Upper limit", *models],
            ranges,
        )
        stages += _figure(root, f"{name}-paired-range", frames, target, unit)
    if group["best"]:
        best = group["best"]
        demand = best["fraction"]
        tier = sum(
            r.get("eligible", False) and r.get("reversed") and r["fraction"] == demand
            for r in new["outcomes"].values()
        )
        stages += (
            f"<p>{tier} of the {len(group['locations'])} tested rate pairs passed "
            f"all fitting checks at the {_pct(demand)} request. Counts across "
            "multiple demands include separate fits of the same equation.</p>"
        )
        stages += (
            f"<details><summary>Strongest protected reversal on the grid, "
            f"{_pct(best['realized'])}</summary>"
            f"<pre>{escape(equation(best['model']))}</pre></details>"
        )
        stages += blocker_report(new["outcomes"], best["realized"])
    return stages


def _selection(root, grid, data):
    rows, figures = [], []
    for key, fold in grid["folds"].items():
        g = grid["groups"][key.split("_")[0]]
        models = {}
        for arm, label in (
            ("scalar", "Scalar"),
            ("baseline", "Earlier menu"),
            ("expanded", "With range fits"),
        ):
            d = fold[arm]
            model = d["selected_model"]
            if model:
                ids = fold["events"]["confirmation"]
                actual = paths._panel(
                    model, [data[e] for e in ids], grid["target"], g["scale"]
                )[0]
                if not np.isclose(
                    actual["mean_nmse"], d["confirmation_nmse"], atol=1e-12
                ):
                    raise ValueError(
                        "Confirmation forecast differs from recorded score"
                    )
                duplicate = next((k for k, m in models.items() if m == model), None)
                if duplicate:
                    label_for_plot = f"{duplicate} / {label}"
                    models.pop(duplicate)
                else:
                    label_for_plot = label
                models[label_for_plot] = model
            rows.append(
                [
                    key,
                    label,
                    d["selected"] or "Abstained",
                    number(d.get("selection_nmse")),
                    number(d["confirmation_nmse"]),
                ]
            )
        if g["witnesses"]:
            frames = _frames(
                data, fold["events"]["confirmation"], grid["target"], models
            )
            figures.append(
                f"<h3>{escape(key)} confirmation events</h3>"
                + _figure(root, key, frames, grid["target"], grid["unit"])
            )
    return _table(
        ["Training rotation", "Menu", "Choice", "Selection NMSE", "Confirmation NMSE"],
        rows,
    ) + "".join(figures)


def _continuous(root, folder, pilot, group, data, target, unit):
    from matplotlib.figure import Figure

    design, arms = pilot["design"], pilot["arms"]
    rows = []
    fig = Figure(figsize=(8, 4.9), dpi=145, layout="constrained")
    ax = fig.subplots()
    grid = np.array(group["grid"]["pairs"])
    ax.scatter(*grid.T, s=12, color="#abb5b4", label="Original 70 rate pairs", zorder=1)
    for name, label, color, marker in (
        ("grid", "Grid control", "#23677f", "s"),
        ("continuous", "Continuous", "#b55d24", "o"),
    ):
        arm = arms[name]
        points = np.array([v["rates"] for v in arm["trace"]])
        ax.scatter(
            *points.T,
            s=39,
            facecolors="none",
            edgecolors=color,
            label=label,
            marker=marker,
        )
        passed = arm["best_eligible"]
        rows.append(
            [
                label,
                arm["requests"],
                arm["unique_rates"],
                arm["off_grid_unique"],
                arm["eligible"],
                number(arm["best_verified"]["fit_nmse"])
                if arm["best_verified"]
                else "—",
                number(passed["fit_nmse"]) if passed else "—",
            ]
        )
        if passed:
            ax.scatter(*passed["rates"], marker="*", color=color, s=120, zorder=3)
    starts = np.array(design["starts"])
    ax.scatter(
        *starts.T, color="#232b30", marker="+", s=60, label="Shared starts", zorder=4
    )
    ax.set(xlabel="Temperature feedback rate", ylabel="Memory decay rate", yscale="log")
    ax.legend(frameon=False, fontsize=9)
    filename = "rate-search.png"
    fig.savefig(root / filename)
    section = (
        "<h2>Grid and continuous optimization at the same budget</h2>"
        f"<p>Both strategies target {_pct(design['signed_fraction'])} recovery. "
        "They share two starting points and the same inner solver. The budget counts "
        "repeat visits and unsuccessful solves.</p>"
        + _table(
            [
                "Strategy",
                "Visits",
                "Distinct pairs",
                "Distinct off grid",
                "Fitting-qualified pairs",
                "Lowest verified fit NMSE",
                "Lowest qualified fit NMSE",
            ],
            rows,
        )
        + f"<figure><img src='{filename}' alt='Grid and continuous rate evaluations'>"
        "<figcaption>Each star marks the lowest fitting NMSE among qualifying visits "
        "in that strategy. Shared visits may overlap.</figcaption></figure>"
    )
    fold_rows = []
    for key, fold in pilot["folds"].items():
        for arm in ("scalar", "grid", "continuous"):
            selected = fold[arm]
            fold_rows.append(
                [
                    key,
                    arm,
                    len(selected.get("eligible_revisions", [])),
                    (
                        "Scalar parent"
                        if selected["selected"] == "parent"
                        else "Revision"
                        if selected["selected"]
                        else "Abstained"
                    ),
                    number(selected.get("selection_nmse")),
                    number(selected["confirmation_nmse"]),
                ]
            )
    section += _table(
        [
            "Rotation",
            "Strategy",
            "Promotable revisions",
            "Choice",
            "Selection NMSE",
            "Confirmation NMSE",
        ],
        fold_rows,
    )
    fit = arms["continuous"]["best_eligible"]
    if fit:
        model = sealed_read(folder / "fits" / f"{fit['id']}.json")["result"]["model"]
        section += (
            "<h3>How the lowest-loss qualified continuous fit transferred</h3>"
            "<p>For each selection panel the plot shows its largest excursion "
            "error relative to the scalar parent's, in target units. These "
            "examples were chosen after both searches finished.</p>"
        )
        models = {"Scalar": group["parent_model"], "Continuous": model}
        examples = []
        for fold in pilot["folds"].values():
            frames = _frames(data, fold["events"]["selection"], target, models)

            def excess(frame):
                span = np.ptp(frame["observed"])
                preds = frame["predictions"]
                return abs(np.ptp(preds["Continuous"]) - span) - abs(
                    np.ptp(preds["Scalar"]) - span
                )

            examples.append(max(frames, key=excess))
        section += _figure(root, "continuous-selection", examples, target, unit)
        section += (
            f"<details><summary>Fitted equation and rates</summary>"
            f"<pre>{escape(equation(model))}</pre></details>"
        )
    return section + link(
        os.path.relpath(folder / "summary.json", root),
        "Continuous-search trace and scores",
    )


def render(root: Path, reference: Path, continuous: Path, public: Path) -> None:
    """Render from the saved fitting decisions and their training trajectories."""
    summary = sealed_read(root / "summary.json")
    comparison = sealed_read(reference / "summary.json")
    pilot = sealed_read(continuous / "summary.json")
    training_sha = _hash(public / "train.json")
    for folder, content in (
        (root, summary),
        (reference, comparison),
        (continuous, pilot),
    ):
        plan = sealed_read(folder / "plan.json")
        choice = sealed_read(folder / "choice.json")
        if (
            content["plan"] != plan["artifact_sha256"]
            or content["choice"] != choice["artifact_sha256"]
            or choice["plan"] != content["plan"]
            or plan["train_sha256"] != training_sha
        ):
            raise ValueError("A report source refers to different decisions")
    range_plan = sealed_read(root / "plan.json")
    pilot_plan = sealed_read(continuous / "plan.json")
    pilot_group = comparison["groups"][pilot_plan["group"]]
    if (
        range_plan["source"] != comparison["plan"]
        or pilot_plan["source"] != pilot_group["search"]
    ):
        raise ValueError("Rate experiments used different reference searches")
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    target, unit = summary["target"], summary["unit"]
    sections = [
        "<h1>Protecting temperature range and fitting continuous rates</h1>",
        "<p>CSTR-hard · public training events · immediate and delayed input term</p>",
    ]
    active = pilot_plan["group"]
    before, after = (
        comparison["groups"][active]["best"],
        summary["groups"][active]["best"],
    )
    if before and after:
        fixed, adaptive = (pilot["arms"][k] for k in ("grid", "continuous"))
        promoted = {
            k
            for fold in pilot["folds"].values()
            for k in fold["continuous"]["eligible_revisions"]
        }
        sections.append(
            "<p>Enforcing the range during fitting raised the largest protected "
            f"grid reversal from <strong>{_pct(before['realized'])}</strong> "
            f"to <strong>{_pct(after['realized'])}</strong>. At the "
            f"{_pct(pilot['design']['signed_fraction'])} target, the continuous search "
            f"found {adaptive['eligible']} fitting-qualified pairs in "
            f"{adaptive['requests']} visits and the grid control found "
            f"{fixed['eligible']} in {fixed['requests']}. "
            f"Of the continuous fits, <strong>{len(promoted)}</strong> qualified "
            "on either selection panel.</p>"
        )
    for name, group in summary["groups"].items():
        if not group["grid"]:
            continue
        sections.append("<h2>Enforcing range on the original grid</h2>")
        sections.append(
            _comparison(
                root,
                reference,
                name,
                comparison["groups"][name],
                group,
                data,
                target,
                unit,
            )
        )
        if pilot["folds"]["a"]["events"]["fitting"] == group["events"]:
            sections.append(
                _continuous(root, continuous, pilot, group, data, target, unit)
            )
    sections.append("<h2>Forecast selection with the complete menu</h2>")
    sections.append(_selection(root, summary, data))
    if (root / "selection-audit.json").exists():
        audit = sealed_read(root / "selection-audit.json")
        if audit["choice"] != summary["choice"]:
            raise ValueError("Selection audit disagrees with saved choices")
        rows = []
        for key, fold in audit["folds"].items():
            if not fold.get("n"):
                continue
            common = [
                row["event"] + " " + row["feature"].replace("_", " ")
                for row in fold["most_frequent_lost"]
                if row["count"] == fold["n"]
            ]
            rows.append(
                [
                    key,
                    fold["n"],
                    fold["counts"]["nmse_within_limit"],
                    fold["counts"]["promoted"],
                    ", ".join(common) or "—",
                ]
            )
        sections.append(
            _table(
                [
                    "Rotation",
                    "New grid fits",
                    "Within NMSE limit",
                    "Promotable",
                    "Earlier selection checks all lost",
                ],
                rows,
            )
        )
        sections.append(link("selection-audit.json", "Per-candidate selection checks"))
    sections.append(
        "<footer>"
        + link("summary.json", "Matched grid results")
        + link("choice.json", "Pre-confirmation choices")
        + "</footer>"
    )
    (root / "REPORT.html").write_text(
        "<!doctype html><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width, initial-scale=1'>"
        "<title>CSTR-hard range and rates</title>"
        f"<style>{STYLE}</style><main>" + "\n".join(sections) + "</main>",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "continuous", "public"):
        parser.add_argument("--" + name, type=Path, required=True)
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
