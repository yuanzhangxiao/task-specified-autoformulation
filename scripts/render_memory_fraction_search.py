"""Render the training-only search over fractions of an observed reversal."""

from __future__ import annotations

import argparse
from fractions import Fraction
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_memory_paths import _frames, contrast_curves, equation
from scripts.report_witness_nonlinear import _figure
from scripts.run_turn_constrained_memory import prior
from scripts.run_witness_memory_paths import _panel


def fraction_plot(path: Path, rows: list[dict]) -> None:
    """Show attempts, numerical fits and empirical survivors across thresholds."""
    x = np.arange(len(rows))
    fig = Figure(figsize=(8.7, 3.8), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    series = [
        ("Prunable before fitting", "skipped", "#a04a2c", "s"),
        ("Verified fit", "verified", "#346a88", "o"),
        ("Passed fitting checks", "eligible", "#6e5494", "^"),
        ("Passed and reproduced both signs", "reversed_eligible", "#00806a", "x"),
    ]
    for label, key, color, marker in series:
        ax.plot(
            x, [r[key] for r in rows], marker=marker, color=color, label=label, lw=1.6
        )
    ticks = np.unique(np.linspace(0, len(rows) - 1, min(8, len(rows))).astype(int))
    ax.set_xticks(ticks, [f"{100 * rows[i]['fraction']:.3g}%" for i in ticks])
    ax.set_xlabel("Requested fraction of both extrema (tested values equally spaced)")
    ax.set_ylabel("Equation and rate combinations")
    ax.set_ylim(bottom=-0.5)
    ax.grid(axis="y", color="#ddd", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside upper center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path)


def _fraction_table(group: dict) -> str:
    return _table(
        [
            "Requested fraction",
            "Combinations",
            "Skipped by any bound",
            "Single-time bound",
            "Summed-time bound",
            "Continuous fraction bound",
            "Verified fits",
            "Passed fitting",
            "Passed and reproduced both signs",
            "Largest measured fraction among passing fits",
        ],
        [
            [
                number(r["fraction"]),
                r["cells"],
                r["skipped"],
                r["single_knot_skipped"],
                r["summed_knot_skipped"],
                r["ceiling_skipped"],
                r["verified"],
                r["eligible"],
                r["reversed_eligible"],
                number(r["max_eligible_realized"]),
            ]
            for r in group["fractions"]
        ],
    )


def _labels(group: dict) -> dict:
    """Choose scored examples by the recorded fitting-only ordering."""
    cases = {}
    for role, label in (
        ("best", "Best passing reversal"),
        ("closest", "Largest fitted fraction under NMSE limit"),
    ):
        if (row := group.get(role)) and row["id"] not in cases:
            cases[row["id"]] = (label, row)
    return dict(cases.values())


def _contrast(
    root: Path, group_name: str, group: dict, data: dict, target: str, unit: str
) -> str:
    """Replay selected examples from the same event weights as the fitting check."""
    examples = _labels(group)
    models = {}
    if parent := group.get("parent_model"):
        models["Scalar parent"] = parent
    models.update({name: row["model"] for name, row in examples.items()})
    if not models or not group["witnesses"]:
        return ""
    frames = _frames(data, group["events"], target, models)
    sections = []
    for index, w in enumerate(group["witnesses"]):
        t, obs, curves = contrast_curves(frames, w["weights"])
        if not np.array_equal(t, w["time"]) or not np.allclose(
            obs, w["observed"], rtol=0, atol=1e-10
        ):
            raise ValueError(
                "Displayed training observations differ from saved contrast"
            )
        lo, hi = int(np.argmin(obs)), int(np.argmax(obs))
        if not obs[lo] < 0 < obs[hi]:
            raise ValueError("Expected a fitting contrast that changes sign")
        path = root / f"{group_name}-witness-{index}.png"
        fig = Figure(figsize=(9, 3.6), dpi=150, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        ax.axhline(0, color="#aaa", lw=0.7)
        for i in (lo, hi):
            ax.axvline(t[i], color="#999", lw=0.8, ls=":")
        ax.plot(t, obs, lw=2.2, color="#262c30", label="Observed")
        rows = [["Observed", number(obs[hi]), number(obs[lo]), "1", "—"]]
        for (label, curve), color, ls in zip(
            curves.items(),
            ("#216685", "#906025", "#4d826d"),
            ("--", "-.", ":"),
            strict=False,
        ):
            ax.plot(t, curve, lw=1.6, color=color, ls=ls, label=label)
            cancellation = np.sum(
                [
                    abs(
                        float(Fraction(w["weights"][f["id"]])) * f["predictions"][label]
                    )
                    for f in frames
                    if f["id"] in w["weights"]
                ],
                axis=0,
            )
            tol = 64 * np.finfo(float).eps * max(1.0, float(max(cancellation)))
            high, low = [0.0 if abs(curve[i]) <= tol else curve[i] for i in (hi, lo)]
            rows.append(
                [
                    label,
                    number(high),
                    number(low),
                    number(min(high / obs[hi], low / obs[lo])),
                    number(np.max(np.abs(curve - obs))),
                ]
            )
        ax.set_xlabel("Time")
        ax.set_ylabel(f"Weighted {target} ({unit})")
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(
            loc="outside upper center",
            ncols=min(len(models) + 1, 3),
            frameon=False,
            fontsize=9,
        )
        fig.savefig(path)
        weights = ", ".join(
            f"{k} ({float(Fraction(v)):+.4g})" for k, v in w["weights"].items()
        )
        sections.extend(
            (
                "<h3>What fraction did the fitted equations actually reproduce?</h3>"
                f"<p>The observed maximum occurs at time {number(t[hi])} and the "
                f"minimum at {number(t[lo])}. The achieved fraction is the smaller "
                "of the two ratios of predicted to observed values at those times. "
                "A negative ratio indicates an incorrect direction.</p>",
                _table(
                    [
                        "Equation",
                        f"At observed maximum ({unit})",
                        f"At observed minimum ({unit})",
                        "Fraction at these extrema",
                        f"Maximum contrast error ({unit})",
                    ],
                    rows,
                ),
                f"<figure><img src='{path.name}' alt='Observed and fitted contrast'>"
                "<figcaption>The same event weights apply at every sampled time. "
                f"{escape(weights)}.</figcaption></figure>",
            )
        )
    for label, row in examples.items():
        failures = row.get("lost_features", [])
        lost = ", ".join(f"{e} {feature.replace('_', ' ')}" for e, feature in failures)
        sections.append(
            f"<details><summary>{escape(label)} · fitted equation</summary>"
            f"<p>Fitting NMSE {number(row['fit_nmse'])}. Requested fraction "
            f"{number(row['fraction'])}, measured {number(row['realized'])}."
            + (
                f" The fit lost previously matched features including {escape(lost)}."
                if lost
                else ""
            )
            + f"</p><pre>{escape(equation(row['model']))}</pre></details>"
        )
    return "".join(sections)


def _decisions(root: Path, summary: dict, data: dict) -> str:
    folds = summary["folds"]
    comparisons = {}
    plots = []
    target, unit = summary["target"], summary["unit"]
    for key, fold in folds.items():
        fitting = fold["events"]["fitting"]
        group = next(g for g in summary["groups"].values() if g["events"] == fitting)
        events = fold["events"]["confirmation"]
        scale = float(
            np.std(np.concatenate([data[e]["targets"][target] for e in fitting]))
        )
        parent = group["parent_model"]
        panel, _ = _panel(parent, [data[e] for e in events], target, scale)
        comparisons[key] = panel.get("mean_nmse")
        if (
            (selected := fold["selected"])
            and selected not in ("parent",)
            and group["witnesses"]
        ):
            models = {
                "Scalar parent": parent,
                "Selected revision": fold["selected_model"],
            }
            frames = _frames(data, events, target, models)
            plots.extend(
                (
                    f"<h3>Confirmation forecasts on {escape(key)}</h3>",
                    _figure(root, key + "-confirmation", frames, target, unit),
                    f"<details><summary>Selected revision {escape(selected)}</summary>"
                    f"<pre>{escape(equation(fold['selected_model']))}</pre></details>",
                )
            )
    return _table(
        [
            "Training rotation",
            "Selection events",
            "Confirmation events",
            "Eligible revisions",
            "Returned equation",
            "Decision",
            "Selection NMSE",
            "Confirmation NMSE",
            "Scalar parent on confirmation",
        ],
        [
            [
                key,
                ", ".join(v["events"]["selection"]),
                ", ".join(v["events"]["confirmation"]),
                len(v["eligible_revisions"]),
                v["selected"] or "None",
                v["reason"].replace("_", " "),
                number(v["selection_nmse"]),
                number(v["confirmation_nmse"]),
                number(comparisons[key]),
            ]
            for key, v in folds.items()
        ],
    ) + "".join(plots)


def _pruning(audit: dict) -> str:
    """Keep an empirical agreement on this finite search distinct from accuracy."""
    rows = [
        ["Combinations in the exhaustive search", audit["cells"]],
        [
            "Additional fits performed only for the exhaustive check",
            audit["separate_audit_fits"],
        ],
        [
            "Identical fitting-eligible candidate IDs",
            "Yes" if audit["eligible_ids_equal"] else "No",
        ],
        ["Identical forecast selections", "Yes" if audit["choices_equal"] else "No"],
    ]
    return (
        "<h2>Did skipping fits change the result?</h2><p>The exhaustive check "
        "fit the combinations the bound would have skipped and reused the shared "
        "results for all other combinations. Each combination counts one term, "
        "one pair of rates and one requested fraction.</p>"
        + _table(["Comparison", "Result"], rows)
    )


def _bounds(group: dict) -> str:
    by_rate = {}
    for cell in group["rate_bounds"]:
        key = (cell["rate_index"], *cell["rates"])
        by_rate.setdefault(key, [])
        ceilings = cell["ceilings"]
        if any(
            c["status"] == "contrast_exceeds_nmse_for_every_fraction" for c in ceilings
        ):
            by_rate[key].append(0.0)
            continue
        certified = [
            c["upper_fraction"] for c in ceilings if c["status"] == "certified_upper"
        ]
        by_rate[key].append(min(certified) if certified else None)
    if not by_rate:
        return ""
    rows = []
    bounds = []
    for (idx, feedback, decay), vals in sorted(by_rate.items()):
        upper = max(vals) if all(v is not None for v in vals) else None
        if upper is not None:
            bounds.append(upper)
        rows.append([idx, number(feedback), number(decay), len(vals), number(upper)])
    return (
        "<h3>What fraction could a different fit still attain?</h3>"
        "<p>Each bound uses the entire weighted curve and lets the equation spend "
        "the full fitting NMSE allowance on that curve alone. It relaxes the "
        "individual event, quiet and shape requirements. For each rate pair the "
        "table gives the largest upper bound among the tested products. A bound "
        "above one leaves complete recovery possible under this screen.</p>"
        f"<p>These bounds exclude half the observed reversal at "
        f"{sum(x < 0.5 for x in bounds)} of {len(by_rate)} tested rate pairs and "
        f"the full reversal at {sum(x < 1 for x in bounds)}. They apply at the "
        "specific tabulated rates.</p><details><summary>Bounds by rate pair</summary>"
        + _table(
            [
                "Rate index",
                "Target feedback",
                "Memory decay",
                "Products",
                "Relaxed fraction upper bound",
            ],
            rows,
        )
        + "</details>"
    )


def _outcome(group: dict) -> str:
    checked = group["fractions"]
    best = group["best"]
    if best:
        result = (
            f"The largest measured fraction among verified fits that reproduced "
            f"both signs and retained the fitting requirements was "
            f"<strong>{number(100 * best['realized'])}%</strong>, with fitting NMSE "
            f"{number(best['fit_nmse'])}."
        )
        if "fraction" in best:
            next_checked = next(
                (r for r in checked if r["fraction"] > best["fraction"]), None
            )
            if next_checked and next_checked["reversed_eligible"] == 0:
                result += (
                    f" The next requested fraction, "
                    f"{number(100 * next_checked['fraction'])}%, gave no "
                    "verified passing reversal."
                )
    else:
        result = (
            "No verified fit in this search both reproduced the observed signs "
            "and retained all the fitting requirements."
        )
    closest = group.get("closest")
    if closest and (best is None or closest["id"] != best["id"]):
        result += (
            f" Under the NMSE ceiling alone, one fitted equation reached "
            f"{number(100 * closest['realized'])}% with NMSE "
            f"{number(closest['fit_nmse'])}."
        )
        if losses := closest.get("lost_features"):
            noun = "feature" if len(losses) == 1 else "features"
            result += f" It lost {len(losses)} {noun} the parent had matched."
    return (
        f"<p>{result}</p><p>The search sampled {len(checked)} requested fractions. "
        "The largest achieved value measures what the checked coefficients could "
        "reproduce. Other coefficients or rates may attain a higher value.</p>"
    )


def render(root: Path, public: Path, summary: dict) -> None:
    """Replay and render forecasts for the sealed training-only search."""
    title = "How much of the observed reversal can the model explain?"
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{title}</title><style>{STYLE}</style></head><body><h1>{title}</h1>",
        f"<p>Public task <code>{escape(summary.get('task', public.name))}</code></p>",
    ]
    if summary["status"] == "complete":
        html.append(
            "<p>The search varies how much of an observed rise and fall a "
            "direct and a delayed input must reproduce. Zero imposes no direction "
            "requirement. In every fit, the original NMSE, protected shape, "
            "quiet-event and turn gates apply. All events used for fitting, "
            "selection and confirmation are public training events. After the first "
            "pass, the search samples seven intermediate fractions where fitting "
            "moves from a passing reversal to no passing reversal. Selection and "
            "confirmation play no part in that refinement.</p>"
        )
        data = prior.fixed.pilot.load_rows(public, "train")
        for g, group in summary["groups"].items():
            html.append(
                f"<h2>Fitting group {escape(g)}</h2>"
                f"<p>Events {escape(', '.join(group['events']))}.</p>"
            )
            if not group["fractions"]:
                html.append(
                    "<p>This panel supplied no reversal for a fraction search.</p>"
                )
                continue
            fig = f"{g}-fractions.png"
            fraction_plot(root / fig, group["fractions"])
            html.extend(
                (
                    _outcome(group),
                    "<p>The three screening rules may identify the same impossible "
                    "fit. The total skipped counts their union. Verified fits, "
                    "fitting-eligible models, and eligible reversals are nested "
                    "sets in the remaining search.</p>",
                    _fraction_table(group),
                    f"<figure><img src='{fig}' alt='Eligibility by fraction'></figure>",
                    _bounds(group),
                    _contrast(root, g, group, data, summary["target"], summary["unit"]),
                )
            )
        if (root / "audit.json").is_file():
            audit = sealed_read(root / "audit.json")
            if (
                audit["summary"] != summary["artifact_sha256"]
                or audit["cells"] != summary["cells"]
            ):
                raise ValueError("Exhaustive comparison belongs to a different search")
            html.append(_pruning(audit))
            rows = [r for g in summary["groups"].values() for r in g["fractions"]]
            single, summed, continuous = (
                sum(r[k] for r in rows)
                for k in (
                    "single_knot_skipped",
                    "summed_knot_skipped",
                    "ceiling_skipped",
                )
            )
            html.append(
                f"<p>The single-time bound would skip {single} combinations. Summing "
                f"lower bounds from multiple times would skip {summed}. The continuous "
                f"fraction bound would skip {continuous}. Together the rules skip "
                f"{summary['skipped']} of {summary['cells']}, with overlap counted "
                "once. These are fit counts. The experiment did not measure elapsed "
                "time saved.</p>"
            )
        else:
            html.append(
                f"<p>The pre-fit bound skipped {summary['skipped']} of "
                f"{summary['cells']} combinations. An exhaustive comparison "
                "is pending.</p>"
            )
        html.extend(
            (
                "<h2>Selection and confirmation on other training events</h2>",
                _decisions(root, summary, data),
            )
        )
    else:
        html.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    (root / "REPORT.html").write_text(
        "".join(html) + "</body></html>", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.public, sealed_read(args.root / "summary.json"))


if __name__ == "__main__":
    main()
