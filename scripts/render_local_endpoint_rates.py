"""Render the training-only comparison of inherited and locally refined ODE rates."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.trajectory_shape_revision import measure_shape
from scripts.render_endpoint_search import _format_axis, _pct
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_memory_paths import _frames, contrast_curves, equation
from scripts.report_witness_nonlinear import _figure
from scripts.run_turn_constrained_memory import prior
from scripts.run_witness_memory_paths import _panel


def contrast_report(root: Path, name: str, group: dict, data, target, unit) -> str:
    """Replay scalar and strongest protected fits on each signed fitting contrast."""
    best = {
        label: fit
        for label, fit in (
            ("Previous grid", group["baseline_best"]),
            ("Local grid", group["best"]),
        )
        if fit is not None
    }
    models = {"Scalar parent": group["parent_model"]} | {
        label: fit["model"] for label, fit in best.items()
    }
    frames = _frames(data, group["events"], target, models)
    section = []
    for j, witness in enumerate(group["witnesses"]):
        t, y, curves = contrast_curves(frames, witness["weights"])
        if not np.array_equal(witness["time"], t) or not np.allclose(
            witness["observed"], y, rtol=0.0, atol=1e-10
        ):
            raise ValueError("Fitting contrast disagrees with training events")
        lo, hi = int(np.argmin(y)), int(np.argmax(y))
        if not y[lo] < 0 < y[hi]:
            raise ValueError("Expected both signs in the registered fitting contrast")
        fig = Figure(figsize=(10.5, 4), dpi=145, layout="constrained")
        ax, zoom = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
        rows = []
        for label, curve in ({"Observed": y} | curves).items():
            curve = np.asarray(curve)
            if label in best:
                endpoints = best[label]["extrema"][2 * j : 2 * j + 2]
                if not np.allclose(
                    [p["predicted"] for p in endpoints],
                    curve[[lo, hi]],
                    atol=1e-8,
                    rtol=1e-9,
                ):
                    raise ValueError("Fitted extrema disagree with the model replay")
            for axis in (ax, zoom):
                color, ls = {
                    "Observed": ("#172f38", "-"),
                    "Scalar parent": ("#7c878b", ":"),
                    "Previous grid": ("#217398", "--"),
                    "Local grid": ("#bd4a27", "-."),
                }[label]
                axis.plot(t, curve, label=label, color=color, ls=ls, lw=1.9)
            rows.append(
                [
                    label,
                    number(curve[hi]),
                    number(curve[lo]),
                    _pct(min(curve[hi] / y[hi], curve[lo] / y[lo])),
                ]
            )
        left, right = sorted(t[[lo, hi]])
        margin = max(0.3 * (right - left), 0.025 * np.ptp(t))
        zoom.set_xlim(max(t[0], left - margin), min(t[-1], right + margin))
        for a, title in ((ax, "Whole intervention"), (zoom, "Observed extrema")):
            _format_axis(a, "Time", f"Weighted {target} ({unit})")
            a.set_title(title, fontsize=11)
            a.axhline(0, c="#929a9c", lw=0.6)
            for pos in (t[lo], t[hi]):
                a.axvline(pos, c="#9ea7ab", lw=0.65, ls=":")
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="outside upper center",
            ncols=len(models) + 1,
            frameon=False,
            fontsize=9,
        )
        fn = f"{name}-contrast-{j}.png"
        fig.savefig(root / fn)
        section.append(
            _table(
                [
                    "Forecast",
                    f"At time {number(t[hi])} ({unit})",
                    f"At time {number(t[lo])} ({unit})",
                    "Fraction recovered at both extrema",
                ],
                rows,
            )
            + f"<figure><img src='{fn}' alt='Observed and simulated contrasts'>"
            "<figcaption>The weighted combination of fitting interventions isolates "
            "the reversal. The two vertical lines mark its measured extrema."
            "</figcaption></figure>"
        )
    for label, model in models.items():
        context = ""
        if label in best:
            fit = best[label]
            context = (
                f"<p>Fit {escape(fit['id'])}, required recovery "
                f"{_pct(fit['fraction'])}, fitting NMSE "
                f"{number(fit['fit_nmse'])}.</p>"
            )
        section.append(
            f"<details><summary>{label} equation</summary>{context}"
            f"<pre>{escape(equation(model))}</pre></details>"
        )
    return "".join(section)


def blocker_report(outcomes: dict, threshold: float) -> str:
    """Identify checks lost by verified fits that achieved a larger reversal."""
    larger = [
        r
        for r in outcomes.values()
        if r.get("reversed")
        and r["realized"] > threshold
        and not np.isclose(r["realized"], threshold, rtol=1e-8, atol=1e-12)
        and r["fit_nmse"] <= prior.fixed.NMSE_LIMIT
        and not r["eligible"]
    ]
    if not larger:
        return (
            "<p>No verified local fit within the NMSE limit achieved a larger "
            "reversal and then failed the remaining fitting checks.</p>"
        )
    counts = Counter((e, f) for r in larger for e, f in r["lost_features"])
    nearest = min(
        larger,
        key=lambda r: (len(r["lost_features"]), -r["realized"], r["fit_nmse"], r["id"]),
    )
    losses = ", ".join(
        f"{e} {f.replace('_', ' ')}" for e, f in nearest["lost_features"]
    )
    return (
        f"<p>{len(larger)} verified fits exceeded {_pct(threshold)} recovery "
        "within the NMSE limit and lost at least one earlier fitting check. "
        "Among those with the fewest losses, the largest reversal was "
        f"{_pct(nearest['realized'])} at fitting NMSE {number(nearest['fit_nmse'])}. "
        f"That fit lost {escape(losses)}.</p>"
        + _table(
            ["Training event", "Lost shape check", "Number of fits"],
            [
                [e, f.replace("_", " "), n]
                for (e, f), n in sorted(counts.items(), key=lambda v: (-v[1], v[0]))
            ],
        )
    )


def next_excursion(root, name, group, outcomes, data, target, unit) -> str:
    """Show the same rate pair under the next verified stronger reversal demand."""
    best = group["best"]
    if best is None:
        return ""
    path = best["id"].rsplit("/", 1)[0]
    stronger = [
        r
        for r in outcomes.values()
        if r.get("reversed")
        and r["id"].rsplit("/", 1)[0] == path
        and r["fraction"] > best["fraction"]
        and r["fit_nmse"] <= prior.fixed.NMSE_LIMIT
    ]
    if not stronger:
        return ""
    next_fit = min(stronger, key=lambda r: r["fraction"])
    events = [e for e, feature in next_fit["lost_features"] if feature == "excursion"]
    if not events:
        return ""
    event = events[0]
    failed = sealed_read(root / name / "fits" / f"{next_fit['id']}.json")["result"]
    labels = {
        _pct(best["fraction"]) + " required": best["model"],
        _pct(next_fit["fraction"]) + " required": failed["model"],
    }
    frames = _frames(data, [event], target, labels)
    frame = frames[0]
    obs, t = frame["observed"], frame["time"]
    observed_range = float(np.ptp(obs))
    rows = []
    for label, y in frame["predictions"].items():
        check = measure_shape(t, obs, y, group["scale"])
        tol = check["witnesses"]["level_tolerance"]
        passed = check["features"]["excursion"]
        if passed != (label == next(iter(labels))):
            raise ValueError("Excursion check differs from the saved fits")
        rows.append([label, number(np.ptp(y)), "Passed" if passed else "Failed"])
    return (
        "<h3>What changes when the required reversal increases?</h3>"
        f"<p>On {escape(event)}, the observed range was {number(observed_range)} "
        f"{escape(unit)}. The allowed range was {number(observed_range - tol)} to "
        f"{number(observed_range + tol)} {escape(unit)}. The two forecasts below use "
        "the same equation and rates as the strongest protected local fit.</p>"
        + _table(["Fitted model", f"Predicted range ({unit})", "Excursion"], rows)
        + _figure(root, f"{name}-excursion", frames, target, unit)
    )


def forecasts(root, summary, data) -> str:
    """Replay sealed decisions and illustrate each search rotation with a witness."""
    rows, plots = [], []
    for name, fold in summary["folds"].items():
        ids = fold["events"]
        group = next(
            g for g in summary["groups"].values() if g["events"] == ids["fitting"]
        )
        models = {}
        for arm, label in (
            ("scalar", "Scalar"),
            ("baseline", "Previous grid"),
            ("expanded", "Previous and local grids"),
        ):
            d = fold[arm]
            if model := d["selected_model"]:
                score = _panel(
                    model,
                    [data[e] for e in ids["confirmation"]],
                    summary["target"],
                    group["scale"],
                )[0]["mean_nmse"]
                if not np.isclose(
                    score, d["confirmation_nmse"], rtol=1e-10, atol=1e-12
                ):
                    raise ValueError(
                        "Confirmation NMSE differs from the saved forecast"
                    )
                duplicate = next((k for k, v in models.items() if v == model), None)
                if duplicate:
                    models[f"{duplicate} / {label}"] = models.pop(duplicate)
                else:
                    models[label] = model
            rows.append(
                [
                    name,
                    label,
                    d["selected"] or "Abstained",
                    number(d.get("selection_nmse")),
                    number(d["confirmation_nmse"]),
                ]
            )
        if group["witnesses"] and models:
            frames = _frames(data, ids["confirmation"], summary["target"], models)
            plots.append(
                f"<h3>{escape(name)} confirmation trajectories</h3>"
                + _figure(root, name, frames, summary["target"], summary["unit"])
            )
    return _table(
        [
            "Training rotation",
            "Candidate portfolio",
            "Selected",
            "Selection NMSE",
            "Confirmation NMSE",
        ],
        rows,
    ) + "".join(plots)


def rate_map(root, name, locations, outcomes):
    """Plot the certified ceilings and the empirical protected recovery separately."""
    by_index = {}
    for row in outcomes.values():
        if row.get("reversed") and row.get("eligible"):
            ix = int(row["id"].split("/")[1])
            by_index[ix] = max(row["realized"], by_index.get(ix, 0.0))
    if not set(by_index) <= set(range(len(locations))):
        raise ValueError("Eligible fit refers to an unregistered rate pair")
    xs, ys = (sorted({r["rates"][k] for r in locations}) for k in (0, 1))
    points = [(xs.index(r["rates"][0]), ys.index(r["rates"][1])) for r in locations]
    if len(set(points)) != len(points):
        raise ValueError("Duplicated rate pair on the local grid")
    fig = Figure(figsize=(10, 5.3), dpi=145, layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for i, (ax, title) in enumerate(
        zip(axes, ("Certified upper bound", "Best protected fit"), strict=True)
    ):
        limits = (
            [r["upper_fraction"] for r in locations]
            if i == 0
            else [by_index.get(j) for j in range(len(points))]
        )
        z = [(j, 100 * v) for j, v in enumerate(limits) if v is not None and v > 0]
        for j, ((a, b), v) in enumerate(zip(points, limits, strict=True)):
            if v is None or v <= 0:
                proven = i == 0 and (
                    locations[j]["status"] == "certified_infeasible" or v is not None
                )
                ax.plot(
                    a,
                    b,
                    marker="x" if proven else ".",
                    color="#777c80",
                    ms=6 if proven else 4,
                    linestyle="none",
                )
        if z:
            sc = ax.scatter(
                [points[j][0] for j, _ in z],
                [points[j][1] for j, _ in z],
                s=95,
                c=[v for _, v in z],
                cmap="viridis",
                edgecolors="#32424d",
                linewidths=0.4,
                vmin=0,
            )
            fig.colorbar(
                sc,
                ax=ax,
                location="bottom",
                shrink=0.85,
                label="Recovery at both extrema (%)",
            )
        ax.set_xticks(range(len(xs)), [f"{x:.3g}" for x in xs], rotation=35, ha="right")
        ax.set_yticks(range(len(ys)), [f"{y:.3g}" for y in ys])
        ax.set(xlabel="Temperature feedback rate", title=title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Memory decay rate")
    fn = f"{name}-rate-map.png"
    fig.savefig(root / fn)
    return (
        f"<figure><img src='{fn}' alt='Certified and protected reversal fractions "
        "at each rate pair'><figcaption>The left scale shows the largest fraction "
        "allowed by linear constraints. A cross excludes positive recovery. "
        "The right scale shows the strongest verified fit passing every fitting "
        "check. A gray dot indicates no available positive value. Each panel "
        "has its own color scale.</figcaption></figure>"
    )


def selection_audit(root, summary, data):
    """Show the selection outcomes of models that passed fitting."""
    path = root / "selection-audit.json"
    if not path.is_file():
        return ""
    audit = sealed_read(path)
    if audit["choice"] != summary["choice"] or audit["plan"] != summary["plan"]:
        raise ValueError("Selection audit uses different forecast choices")
    table, examples, plots = [], [], []
    for name, record in audit["folds"].items():
        fold = summary["folds"][name]
        g = next(
            g
            for g in summary["groups"].values()
            if g["events"] == fold["events"]["fitting"]
        )
        if audit["search"][name] != g["search"]:
            raise ValueError("Selection audit uses different fitting results")
        if not record["n"]:
            continue
        c = record["counts"]
        most = record["most_frequent_failures"]
        table.append(
            [
                name,
                record["n"],
                c["nmse_within_limit"],
                c["all_selection_shapes_pass"],
                c["promoted"],
                number(record["lowest_selection_nmse"]["nmse"]),
                number(record["parent_selection_nmse"]),
            ]
        )
        if not most:
            continue
        best = g["best"]
        if best["id"] != record["best_fitting_id"]:
            raise ValueError("Representative selection forecast differs from fitting")
        losses = record["fitting_best"]["failed_selection_features"]
        matching = [r for r in most if [r["event"], r["feature"]] in losses]
        if not matching:
            continue
        r = matching[0]
        e, f = r["event"], r["feature"]
        if e not in fold["events"]["selection"]:
            raise ValueError("The selected example is outside its registered panel")
        models = {"Scalar parent": g["parent_model"], "Local fit": best["model"]}
        frames = _frames(data, [e], summary["target"], models)
        w = record["selection_witnesses"]["fitting_best"][e]["largest_error"]
        t = w["time"]
        examples.append(
            [
                name,
                e,
                f.replace("_", " "),
                f"{r['count']} / {record['n']}",
                number(record["fitting_best"]["mean_nmse"]["selection"]),
                number(t),
                number(w["observed"]),
                number(w["predicted"]),
            ]
        )
        plots.append(
            _figure(
                root,
                name + "-selection-example",
                frames,
                summary["target"],
                summary["unit"],
            )
        )
    if not table:
        return ""
    content = (
        "<h3>Which fitting successes transferred to selection events?</h3>"
        + _table(
            [
                "Training rotation",
                "New protected fits",
                "Within NMSE limits",
                "Passed all selection shapes",
                "Eligible for selection",
                "Lowest new selection NMSE",
                "Parent selection NMSE",
            ],
            table,
        )
    )
    if examples:
        unit = summary["unit"]
        content += (
            "<p>The examples pair the strongest fitting recovery with the most "
            "frequent selection failure it also experienced. The last three "
            "columns show its largest pointwise error on that event.</p>"
            + _table(
                [
                    "Rotation",
                    "Selection event",
                    "Missed check",
                    "Fits missing that check",
                    "Representative selection NMSE",
                    "Time",
                    f"Observed ({unit})",
                    f"Simulated ({unit})",
                ],
                examples,
            )
            + "".join(plots)
        )
    return (
        content
        + "<p><a href='selection-audit.json'>Selection checks by candidate</a></p>"
    )


def render(root: Path, public: Path) -> None:
    """Render only sealed training results and validate the displayed forecasts."""
    summary = sealed_read(root / "summary.json")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<style>{STYLE}</style><title>Refining ODE rates</title></head><body>"
        "<h1>Can different rates recover the observed reversal?</h1>"
    ]
    if summary["status"] == "complete":
        plan = sealed_read(root / "plan.json")
        choice = sealed_read(root / "choice.json")
        if (
            summary["plan"] != plan["artifact_sha256"]
            or summary["choice"] != choice["artifact_sha256"]
            or hashlib.sha256((public / "train.json").read_bytes()).hexdigest()
            != plan["train_sha256"]
        ):
            raise ValueError("Report inputs differ from the sealed experiment")
        data = prior.fixed.pilot.load_rows(public, "train")
        for name, g in summary["groups"].items():
            loc = g["locations"]
            if not loc:
                continue
            if [r["rate_index"] for r in loc] != list(range(len(loc))):
                raise ValueError(
                    "The registered grid indices must match the rate table"
                )
            result = sealed_read(root / name / "search.json")
            if result["artifact_sha256"] != g["search"] or result["locations"] != loc:
                raise ValueError("Fitting outcomes differ from the sealed group")
            outcomes = result["outcomes"]
            cells, skipped = (sum(r[key] for r in loc) for key in ("cells", "skipped"))
            if len(outcomes) != cells - skipped:
                raise ValueError("Missing unscreened fit outcomes")
            old, new = g["baseline_best"], g["best"]
            previous = _pct(old["realized"]) if old else "unavailable"
            local = _pct(new["realized"]) if new else "no verified reversal"
            ties = (
                sum(
                    r.get("eligible", False)
                    and r["reversed"]
                    and np.isclose(
                        r["realized"], new["realized"], rtol=1e-8, atol=1e-12
                    )
                    for r in outcomes.values()
                )
                if new
                else 0
            )
            gain = max([0.0] + [r["realized"] for r in (old, new) if r])
            reasons = Counter(
                reason for r in loc for reason in r["exclusions"].values()
            )
            upper = [r for r in loc if r["status"] == "certified_upper"]
            bound_text = ""
            if upper:
                peak = max(upper, key=lambda r: r["upper_fraction"])
                a, b = peak["rates"]
                scope = (
                    "certified"
                    if all(
                        r["status"] in ("certified_infeasible", "certified_upper")
                        for r in loc
                    )
                    else "available"
                )
                bound_text = (
                    f"<p>The largest {scope} upper bound was "
                    f"<strong>{_pct(peak['upper_fraction'])}</strong>, "
                    f"at feedback {number(a)} and decay {number(b)}. "
                    "It allows any coefficients satisfying the linear protections. "
                    "The full trajectory and NMSE checks further restrict the fits.</p>"
                )
            parts.extend(
                [
                    f"<h2>Fitting panel {escape(name)}</h2>",
                    f"<p>Earlier grid recovery was <strong>{previous}</strong>. "
                    f"The local grid recovered <strong>{local}</strong> "
                    "while preserving earlier successful trajectory checks. Recovery "
                    "is the smaller fraction at the two observed extrema. "
                    f"{ties} local fits attained the displayed best recovery.</p>",
                    f"<p>Fitting events {escape(', '.join(g['events']))}. The search "
                    "takes the input term and rate pair with the largest certified "
                    "upper bound on the previous grid. It varies the two rates, "
                    "fits the same equations, and keeps the earlier candidates "
                    "available during selection.</p>",
                    _table(
                        [
                            "Rate pairs",
                            "Rate and fraction combinations",
                            "Excluded before fitting",
                            "Attempted fits",
                            "Verified fits",
                            "Protected fits reproducing both signs",
                        ],
                        [
                            [
                                len(loc),
                                cells,
                                skipped,
                                len(outcomes),
                                sum("fit_nmse" in r for r in outcomes.values()),
                                sum(
                                    bool(r.get("eligible") and r.get("reversed"))
                                    for r in outcomes.values()
                                ),
                            ]
                        ],
                    ),
                    _table(
                        ["Pre-fit exclusion", "Combinations"],
                        [[k.replace("_", " "), n] for k, n in sorted(reasons.items())],
                    )
                    if reasons
                    else "",
                    bound_text,
                    rate_map(root, name, loc, outcomes),
                    "<h3>Which fitting checks limit larger reversals?</h3>",
                    blocker_report(outcomes, gain),
                    next_excursion(
                        root,
                        name,
                        g,
                        outcomes,
                        data,
                        summary["target"],
                        summary["unit"],
                    ),
                    "<h3>Observed and fitted reversal</h3>",
                    contrast_report(
                        root, name, g, data, summary["target"], summary["unit"]
                    ),
                ]
            )
        parts.extend(
            [
                "<h2>Model selection and forecasts</h2>"
                "<p>Selection and confirmation each use four training events outside "
                "the fitting panel. The second rotation swaps these panels with "
                "each fitted equation fixed. All scores use training events.</p>",
                forecasts(root, summary, data),
                selection_audit(root, summary, data),
                "<footer><a href='plan.json'>Plan</a>"
                "<a href='choice.json'>Sealed selections</a>"
                "<a href='summary.json'>Results</a></footer>",
            ]
        )
    else:
        parts.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    (root / "REPORT.html").write_text(
        "".join(parts) + "</body></html>", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--public", required=True, type=Path)
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
