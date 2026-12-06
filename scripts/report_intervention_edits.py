"""Replay single-input intervention forecasts after the model choices are frozen."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_isolated_input_revision as prior
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_nonlinear import _figure
from scripts.run_public_cstr_discovery import inputs, load_rows, metadata


def isolated_events(data: dict, channel: str) -> list[str]:
    """Identify schedules where only the requested input varies in time."""
    found = []
    for key, row in sorted(data.items()):
        if not key.startswith("train_") or channel not in row["supplied"]:
            raise ValueError("Expected a public training event and declared input")
        changed = {k for k, v in row["supplied"].items() if np.ptp(v) > 0}
        if changed == {channel}:
            found.append(key)
    return found


def metrics(t, observed, predicted) -> dict:
    """Measure range, earliest sampled maximum and whole-event forecast error."""
    t, y, p = (np.asarray(v, dtype=float) for v in (t, observed, predicted))
    if (
        t.ndim != 1
        or not t.size
        or y.shape != t.shape
        or p.shape != t.shape
        or not all(np.isfinite(v).all() for v in (t, y, p))
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Expected finite aligned observations and forecasts")
    span, peak = float(np.ptp(p)), float(t[np.argmax(p)])
    return {
        "range": span,
        "peak_time": peak,
        "range_error": abs(span - float(np.ptp(y))),
        "peak_time_error": abs(peak - float(t[np.argmax(y)])),
        "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
    }


def improves_across(events, revised, reference, measures) -> bool:
    """Require a strict improvement in every named measure on each event."""
    if not events or not measures:
        raise ValueError("A comparison needs events and error measures")
    return all(
        revised[e][m] < reference[e][m] - 1e-10 * max(1.0, abs(reference[e][m]))
        for e in events
        for m in measures
    )


def predict(model, row, target):
    if "added_input_product" in model:
        from autoformalism.research.intervention_input_routes import forecast

        return forecast(model, **inputs(row, target))
    return prior.run.forecast(model, row, target)


def measure(model, data, events, target):
    return {
        key: metrics(
            data[key]["time"],
            data[key]["targets"][target],
            predict(model, data[key], target),
        )
        for key in events
    }


def shared_selection_losses(fold, new_keys):
    """Find earlier scalar successes lost by every new fitting-qualified forecast."""
    if not new_keys:
        return []
    events = set(fold["selection"])
    diagnostics = fold["menus"]["expanded"]["diagnostics"]
    lost = [
        {(e, f) for e, f in diagnostics[key]["lost"] if e in events} for key in new_keys
    ]
    return sorted(set.intersection(*lost))


def equation(model):
    term = model.get("added_input_product", {})
    if term.get("route") != "increment":
        return prior.edited_equation(model)
    lines = prior.equation(model).splitlines()
    g = term["coefficient"]
    lines[0] += f" {'+' if g >= 0 else '-'} {abs(g):.7g} dP/dt"
    return "\n".join([*lines, "P = " + prior.term_text(term)])


def forecast_panel(root, events, data, models, target, unit, name):
    frames, scores = [], []
    for key in events:
        row = data[key]
        y = row["targets"][target]
        curves = {k: predict(v, row, target) for k, v in models.items()}
        frames.append(
            {"id": key, "time": row["time"], "observed": y, "predictions": curves}
        )
        for label, curve in {"Observed": y, **curves}.items():
            m = metrics(row["time"], y, curve)
            scores.append(
                [
                    key,
                    label,
                    number(m["range"]),
                    number(m["peak_time"]),
                    number(m["rmse"]),
                ]
            )
    return _figure(root, name, frames, target, unit) + _table(
        ["Event", "Equation", f"Range ({unit})", "Time of maximum", f"RMSE ({unit})"],
        scores,
    )


def render(root: Path, public: Path, reference: Path):
    """Report conditional nomination separately from the jointly refitted forecasts."""
    s, roster, fit, plan, choice = (
        sealed_read(root / f"{k}.json")
        for k in ("summary", "fitting-roster", "fitting", "plan", "choice")
    )
    archive = sealed_read(reference / "fitting.json")
    old_roster = sealed_read(reference / "fitting-roster.json")
    if not (
        s["plan"] == roster["plan"] == plan["artifact_sha256"]
        and s["roster"] == fit["roster"] == roster["artifact_sha256"]
        and s["choice"] == choice["artifact_sha256"]
        and s["fitting"] == choice["fitting"] == fit["artifact_sha256"]
        and s["folds"] == choice["folds"]
        and s["arms"] == fit["arms"]
        and plan["train_sha256"] == prior.run.prior._hash(public / "train.json")
        and plan["reference"] == archive["artifact_sha256"]
        and archive["roster"] == old_roster["artifact_sha256"]
    ):
        raise ValueError("Mismatched experiment, training or forecast receipts")
    edits = {f"edit-{i}": e for i, e in enumerate(roster["edits"], 1)}
    ranking = roster["ranking"]
    data = load_rows(public, "train")
    target, units = metadata(public)
    if target != roster["target"]:
        raise ValueError("Public target differs")

    def model(key):
        if key == "parent":
            return fit["scalar"]
        arm = key.split("/")[0]
        pair = fit["outcomes"][key]["rates"]
        folder = root if arm in edits else reference
        identity = (
            [roster["artifact_sha256"], key, pair, edits[arm]]
            if arm in edits
            else [old_roster["artifact_sha256"], arm, pair]
        )
        receipt = sealed_read(folder / "fits" / f"{key}.json")
        if receipt["upstream"] != prior.run.paths.digest(identity):
            raise ValueError("Model belongs to a different trial")
        return receipt["result"]["model"]

    route_label = {
        "direct": "Immediate",
        "memory": "Through memory",
        "increment": "Input change",
    }
    names = {"control": "Unedited memory", "revision": "Previous immediate edit"} | {
        k: route_label[e["route"]] + " · " + prior.term_text(e["term"])
        for k, e in edits.items()
    }
    labels = {"parent": "Scalar parent"} | {
        a["best_eligible"]: names[k] for k, a in s["arms"].items() if a["best_eligible"]
    }
    models = {label: model(k) for k, label in labels.items()}
    isolate = isolated_events(data, roster["focus"])
    held = sorted(set(isolate) - set(roster["fitting_events"]))
    if not held:
        raise ValueError("No separate single-input event for the requested diagnostic")
    range_rmse = ("range_error", "rmse")
    center = measure(fit["scalar"], data, held, target)
    event_stats = {"parent": center}
    comparisons = {}
    for k, o in fit["outcomes"].items():
        arm, rid = k.split("/")
        if arm not in edits or not o["eligible"]:
            continue
        forecast = measure(model(k), data, held, target)
        event_stats[k] = forecast
        paired = "control/" + rid
        if paired not in event_stats and "fit_nmse" in fit["outcomes"][paired]:
            event_stats[paired] = measure(model(paired), data, held, target)
        comparisons[k] = {
            "vs_scalar": {
                m: improves_across(held, forecast, center, [m]) for m in range_rmse
            },
            "vs_scalar_both": improves_across(held, forecast, center, range_rmse),
            "vs_unedited_both": improves_across(
                held, forecast, event_stats[paired], range_rmse
            )
            if paired in event_stats
            else None,
        }
    audit = sealed_write(
        root / "feed-audit.json",
        {
            "summary": s["artifact_sha256"],
            "focus": roster["focus"],
            "events": held,
            "metrics": event_stats,
            "comparisons": comparisons,
        },
    )
    rows = []
    for k, v in s["arms"].items():
        members = [c for key, c in comparisons.items() if key.startswith(k + "/")]
        matched = [
            v["vs_unedited_both"] for v in members if v["vs_unedited_both"] is not None
        ]
        rows.append(
            [
                names[k],
                v["requests"],
                v["verified"],
                v["eligible"],
                number(fit["outcomes"][v["best_eligible"]]["fit_nmse"])
                if v["best_eligible"]
                else "—",
                sum(c["vs_scalar_both"] for c in members) if k in edits else "—",
                f"{sum(matched)}/{len(matched)}" if k in edits else "—",
            ]
        )
    sections = [
        "<h1>Can an edit improve the feed-temperature response?</h1>",
        "<p>CSTR-hard · eight fitting events · two four-event selection panels "
        "drawn from public training</p>",
        "<h2>Did an edit earn promotion?</h2>",
        _table(
            [
                "Selection panel",
                "Selection with archived fits",
                "Selection with new fits",
                "Promotable new fits",
                "Selected NMSE",
                "Confirmation NMSE",
            ],
            [
                [
                    name.upper(),
                    labels.get(
                        f["menus"]["previous"]["selected"],
                        f["menus"]["previous"]["selected"],
                    ),
                    labels.get(
                        f["menus"]["expanded"]["selected"],
                        f["menus"]["expanded"]["selected"],
                    ),
                    sum(
                        k.split("/")[0] in edits
                        for k in f["menus"]["expanded"]["eligible_revisions"]
                    ),
                    number(f["menus"]["expanded"]["selection_nmse"]),
                    number(
                        s["confirmation"][name][f["menus"]["expanded"]["selected"]][
                            "mean_nmse"
                        ]
                    ),
                ]
                for name, f in s["folds"].items()
            ],
        ),
        f"<p>The new edits shared {s['requests']} joint fitting attempts, with "
        f"{len(roster['pairs'])} rate pairs per edit. We replayed the previous fits. "
        "Selection protects previously correct trajectory features. The two panels "
        "exchange roles for confirmation. Both contain public training events "
        "used in earlier development.</p>",
        "<h2>What the fitting events predicted about each edit</h2>",
        "<p>Each row adds one coefficient. For each informative fitting event, "
        "estimate that coefficient on the other informative events and count "
        "whether it lowers forecast error on the omitted event. The inherited "
        "coefficients and rates stay fixed during ranking. Rank first by improvements "
        "on isolated feed-temperature events, then on all informative events, then "
        "by worst and mean NMSE reduction. Negative values mean higher error.</p>",
        _table(
            [
                "Rank",
                "Term",
                "Placement",
                "Improved / informative feed events",
                "Improved / all informative events",
                "Worst NMSE reduction",
                "Mean reduction",
                "Joint fit",
            ],
            [
                [
                    r["rank"],
                    prior.term_text(r["term"]),
                    route_label[r["route"]],
                    f"{r['target_improved']}/{r['target_informative']}",
                    f"{r['all_improved']}/{r['all_informative']}",
                    number(r["worst_decrease"]),
                    number(r["mean_decrease"]),
                    "Archived"
                    if r["previously_tested"]
                    else (
                        "New"
                        if any(e["rank"] == r["rank"] for e in edits.values())
                        else "—"
                    ),
                ]
                for r in ranking["candidates"]
                if r["eligible"]
            ],
        ),
        f"<p>The algorithm evaluated {len(ranking['candidates'])} combinations. "
        "Eligibility requires a response on at least two fitting events, including one "
        "isolated intervention on the target input.</p>",
        _table(
            ["Edit", "Omitted fitting event", "Inputs varied", "NMSE reduction"],
            [
                [
                    route_label[r["route"]] + " · " + prior.term_text(r["term"]),
                    key,
                    ", ".join(
                        n for n, xs in data[key]["supplied"].items() if np.ptp(xs) > 0
                    ),
                    number(ev["decrease"]),
                ]
                for r in ranking["candidates"]
                if r["eligible"]
                for key, ev in r["events"].items()
                if ev["decrease"] is not None
            ],
        ),
        "<h2>What happened after fitting all coefficients together</h2>",
        _table(
            [
                "Representative chosen on fitting events",
                "Fitting NMSE",
                *[f"Selection {name.upper()} NMSE" for name in s["folds"]],
            ],
            [
                [
                    label,
                    number(
                        fit["scalar_fitting"]["mean_nmse"]
                        if key == "parent"
                        else fit["outcomes"][key]["fit_nmse"]
                    ),
                    *[
                        number(f["fixed_comparisons"][key]["mean_nmse"])
                        for f in s["folds"].values()
                    ],
                ]
                for key, label in labels.items()
            ],
        ),
        _table(
            [
                "Family",
                "Rate pairs",
                "Verified",
                "Passed fitting",
                "Lowest passing fit NMSE",
                "Beat scalar on both measures",
                "Beat matched unedited / comparable",
            ],
            rows,
        ),
        "<p>The last two columns require lower whole-event RMSE and smaller "
        f"temperature-range error on every feed-only event outside fitting "
        f"({escape(', '.join(held))}). The matched comparison requires a verified "
        "unedited forecast at the same rate pair. These measures describe the "
        "forecasts after selection.</p>",
        _table(
            ["Selection panel", "Scalar checks lost by every new qualifying fit"],
            [
                [
                    name.upper(),
                    ", ".join(
                        f"{e} {v.replace('_', ' ')}"
                        for e, v in shared_selection_losses(f, comparisons)
                    )
                    or "—",
                ]
                for name, f in s["folds"].items()
            ],
        ),
        "<h2>Measured and predicted temperatures</h2>",
        "<p>Each family contributes the forecast with the lowest fitting NMSE among "
        "its fitting-qualified candidates. Peak time is the earliest sampled maximum. "
        "Selection separately compares all prominent turns.</p>",
    ]
    for label, group in (
        ("Fitting", [k for k in isolate if k in roster["fitting_events"]]),
        ("Outside fitting", held),
    ):
        if group:
            sections.extend(
                [
                    f"<h3>{label} · feed temperature alone varies</h3>",
                    forecast_panel(
                        root,
                        group,
                        data,
                        models,
                        target,
                        units[target],
                        label.lower().replace(" ", "-"),
                    ),
                ]
            )
    sections.append("<h2>Forecast equations</h2>")
    for label, fitted in models.items():
        sections.append(
            f"<h3>{escape(label)}</h3><pre>{escape(equation(fitted))}</pre>"
        )
    sections.append(
        "<footer>"
        + " ".join(
            link(k + ".json", v)
            for k, v in (
                ("fitting-roster", "All edit rankings"),
                ("fitting", "Fitting evidence"),
                ("choice", "Selection decisions"),
                ("feed-audit", "Per-event comparisons"),
                ("summary", "Complete result"),
            )
        )
        + "</footer>"
    )
    (root / "REPORT.html").write_text(
        "<!doctype html><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'>"
        + f"<title>Cross-intervention edit ranking</title><style>{STYLE}</style><main>"
        + "\n".join(sections)
        + "</main>",
        encoding="utf-8",
    )
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "reference"):
        cli.add_argument("--" + name, type=Path, required=True)
    render(**vars(cli.parse_args()))
