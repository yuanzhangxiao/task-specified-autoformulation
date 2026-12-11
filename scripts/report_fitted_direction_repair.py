"""Render a training-only comparison of fitted pathway directions and repairs."""

from __future__ import annotations

import argparse
import base64
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.freeze_candidates import describe
from scripts.report_bounded_rehearsal import STYLE, TARGETS, link, number
from scripts.report_t2_meal_revision_policy import _table

PARTITIONS = ("fit", "diagnosis", "confirmation")


def _roles(summary: dict) -> dict[str, str]:
    """Keep the comparison frozen at diagnosis, including an unsuccessful selection."""
    roles = {summary["anchor_id"]: "Parent"}
    diagnostic = summary["diagnostic_id"]
    if diagnostic:
        roles[diagnostic] = "Constrained comparison"
    selected = summary["selected"]
    if selected:
        roles[selected] = "Confirmed repair" if summary["accepted"] else "Selected"
    return roles


def _verify(summary: dict, curves: dict) -> None:
    """Check receipt linkage, partition membership and every saved curve's NMSE."""
    if summary["curves_sha256"] != curves["artifact_sha256"]:
        raise ValueError("Confirmation curves differ from the sealed summary")
    split = summary["split"]
    ids = [event for part in PARTITIONS for event in split[part]]
    if len(set(ids)) != len(ids) or any(not e.startswith("train_") for e in ids):
        raise ValueError("Expected disjoint partitions of public training events")
    if set(curves["events"]) != set(split["confirmation"]):
        raise ValueError("Confirmation curve roster differs from the declared split")
    records = {c["id"]: c for c in summary["candidates"]}
    if (
        len(records) != len(summary["candidates"])
        or (set(_roles(summary)) | set(curves["predictions"])) - records.keys()
    ):
        raise ValueError("Confirmation curve or decision references an unknown model")
    scales = summary["scales"]
    if not scales or any(not np.isfinite(s) or s <= 0 for s in scales.values()):
        raise ValueError("Invalid fitting scales")
    for row in curves["events"].values():
        time = np.asarray(row["time"], dtype=float)
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
            or set(row["targets"]) != set(scales)
        ):
            raise ValueError("Invalid confirmation grid or target inventory")
        for values in row["targets"].values():
            if np.shape(values) != time.shape or not np.isfinite(values).all():
                raise ValueError("Invalid confirmation observations")
    for key, c in records.items():
        panel = c.get("panels", {}).get("confirmation", {})
        predicted = curves["predictions"].get(key, {})
        scored = panel.get("events", {})
        if set(predicted) != {e for e, score in scored.items() if score["targets"]}:
            raise ValueError(f"Forecast coverage differs from the score for {key}")
        for event, pred in predicted.items():
            row = curves["events"][event]
            if set(pred) != set(scored[event]["targets"]):
                raise ValueError(
                    f"Confirmation target roster differs for {key}/{event}"
                )
            for target, values in pred.items():
                if np.shape(values) != np.shape(row["time"]):
                    raise ValueError(
                        f"Confirmation time grid differs for {key}/{event}"
                    )
                error = np.asarray(values) - row["targets"][target]
                nmse = np.mean((error / scales[target]) ** 2)
                stored = scored[event]["targets"][target]["nmse"]
                if not np.isclose(nmse, stored, rtol=1e-9, atol=1e-12):
                    raise ValueError(f"Confirmation NMSE differs for {key}/{event}")


def _figure(
    path: Path, curves: dict, roles: dict[str, str], targets: list, time_label: str
) -> str:
    """Compare every scored confirmation trajectory on common target axes."""
    events = sorted(curves["events"].items())
    fig = Figure(
        figsize=(3.35 * len(events), 2.2 * len(targets) + 0.6), layout="constrained"
    )
    axes = fig.subplots(
        len(targets), len(events), sharex="col", sharey="row", squeeze=False
    )
    styles = (("#a84a2b", "--"), ("#167076", "-."), ("#584a95", ":"))
    legend = {}
    for col, (event, row) in enumerate(events):
        for i, target in enumerate(targets):
            ax = axes[i, col]
            (legend["Observed"],) = ax.plot(
                row["time"], row["targets"][target], lw=2.0, color="#262a30"
            )
            for (key, label), (color, linestyle) in zip(
                roles.items(), styles, strict=False
            ):
                pred = curves["predictions"].get(key, {}).get(event, {})
                if target in pred:
                    (legend[label],) = ax.plot(
                        row["time"],
                        pred[target],
                        color=color,
                        linestyle=linestyle,
                        linewidth=1.7,
                    )
            if not i:
                ax.set_title(event, fontsize=10)
            if not col:
                ax.set_ylabel(TARGETS.get(target, target))
            if i == len(targets) - 1:
                ax.set_xlabel(time_label)
            ax.grid(axis="y", color="0.88", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        legend.values(),
        legend,
        loc="outside upper center",
        frameon=False,
        ncols=len(legend),
    )
    fig.savefig(path, dpi=145)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "<figure><img alt='Observed and predicted targets for each confirmation event' "
        f"src='data:image/png;base64,{encoded}'></figure>"
    )


def _direction_rows(roles: dict, candidates: dict) -> list[list]:
    """Show the first resolved response and the parallel-path total when available."""
    rows = []
    for key, candidate in candidates.items():
        label = roles.get(key, key)
        review = candidate.get("directions", {}).get("confirmation", {})
        for f in review.get("findings", []):
            w = f.get("witness") or {}
            total = w.get("total_response") or {}
            rows.append(
                [
                    label,
                    f["id"],
                    f["status"],
                    w.get("event", "—"),
                    number(w.get("time")),
                    "—" if w.get("derivative_order") is None else w["derivative_order"],
                    number(w.get("gain")),
                    "—"
                    if total.get("derivative_order") is None
                    else total["derivative_order"],
                    number(total.get("gain")),
                    f.get("reason") or "—",
                ]
            )
    return rows


def _meal_effects(roles: dict, candidates: dict, rule: dict) -> str:
    """Integrate an isolated linear meal-rate term only for exogenously driven Gp."""
    source = "meal_rate_g_per_min"
    if (rule["source"], rule["target"]) != (source, "Gp"):
        return ""
    pairs = []
    for key, role in roles.items():
        model = candidates[key]["model"]
        if not model:
            continue
        terms = model["terms"]["Gp"]
        if any(set(t["channels"]) - set(model["supplied"]) for t in terms):
            continue
        driven = [t for t in terms if source in t["channels"]]
        if len(driven) == 1 and driven[0]["kind"] == "level":
            pairs.append(f"{escape(role)} {90 * driven[0]['coefficient']:+.3f} mg/kg")
    if not pairs:
        return ""
    return (
        "<p>For an added 90 g meal pulse, the modeled final glucose changes are "
        + ", ".join(pairs)
        + ". These equations integrate the meal rate directly. The initial state and "
        "all other supplied trajectories, including tissue glucose and endogenous "
        "glucose production, are held fixed.</p>"
    )


def _candidate_tables(records: list[dict], roles: dict) -> str:
    """Present forecast quality and decision components for every attempted repair."""
    scores, checks = [], []
    for c in records:
        key = c["id"]
        name = c["kind"].replace("_", " ")
        for field, action in (("added_term", "Add"), ("removed_term", "Drop")):
            if term := c.get(field):
                name = f"{action} {term['kind']} ({', '.join(term['channels'])})"
        panels = c.get("panels", {})
        scores.append(
            [
                key,
                roles.get(key, "Comparison"),
                name,
                *(number(panels.get(p, {}).get("mean")) for p in PARTITIONS),
                *(
                    c.get("directions", {}).get(p, {}).get("status", "—")
                    for p in PARTITIONS
                ),
            ]
        )
        for part in PARTITIONS:
            panel = panels.get(part, {})
            lost = c.get("protection", {}).get(part, {}).get("lost")
            disposition = c.get("eligible", {}).get(part)
            checks.append(
                [
                    key,
                    part,
                    "—"
                    if disposition is None
                    else ("Passed" if disposition else "Failed"),
                    len(panel["hard_issues"]) if "hard_issues" in panel else "—",
                    f"{panel['shape_failures']} / {panel['shape_checks']}"
                    if "shape_checks" in panel
                    else "—",
                    ", ".join(c.get("reasons", {}).get(part, []))
                    or c.get("failure")
                    or "—",
                    len(lost) if lost is not None else "—",
                    ", ".join(
                        f"{x['event']} {x['target']} {x['feature'].replace('_', ' ')}"
                        for x in lost or []
                    )
                    or "—",
                ]
            )
    return (
        _table(
            [
                "Candidate",
                "Role",
                "Fit",
                "Fitting NMSE",
                "Diagnosis NMSE",
                "Confirmation NMSE",
                "Fitting directions",
                "Diagnosis directions",
                "Confirmation directions",
            ],
            scores,
        )
        + "<h3>Eligibility and protected shapes</h3>"
        + _table(
            [
                "Candidate",
                "Partition",
                "Eligibility",
                "Hard forecast issues",
                "Misses / shape checks",
                "Decision reasons",
                "Previously passing checks lost",
                "Lost checks",
            ],
            checks,
        )
    )


def render(root: Path) -> Path:
    """Write an HTML report and a standalone PNG from two sealed training receipts."""
    summary = sealed_read(root / "summary.json")
    reasons = "".join(f"<li>{escape(r)}</li>" for r in summary["decision_reasons"])
    if not summary["rule"] and not summary.get("curves_sha256"):
        return _write(
            root,
            [
                "<h1>Fitted pathway direction and repair</h1>",
                f"<p>{escape(summary['task'])} · <b>Abstained before repair</b></p>",
                f"<ul>{reasons}</ul>",
                _candidate_tables(summary["candidates"], {}),
                link("summary.json", "Sealed decisions"),
            ],
        )
    curves = sealed_read(root / "curves.json")
    _verify(summary, curves)
    records = {c["id"]: c for c in summary["candidates"]}
    roles = _roles(summary)
    targets = list(summary["scales"])
    time_label = "Time (min)" if summary["task"] == "t2-easy" else "Time"
    if summary["accepted"]:
        decision = f"Confirmed repair · {summary['selected']}"
    elif summary["selected"]:
        decision = f"Abstained after confirmation · {summary['selected']}"
    else:
        decision = "Abstained at diagnosis"
    rule = summary["rule"]
    sign = {1: "positive", -1: "negative"}[rule["expected_sign"]]
    sections = [
        "<h1>Fitted pathway direction and repair</h1>",
        f"<p>{escape(summary['task'])} · <b>{escape(decision)}</b></p>",
        f"<p>The repair targeted a {sign} local response from "
        f"{escape(rule['source'])} to {escape(rule['target'])} with the other supplied "
        "histories fixed. NMSE averages scaled errors across events and targets.</p>",
        f"<ul>{reasons}</ul>" if reasons else "",
        "<h2>Confirmation trajectories</h2>",
        "<p>The parent, constrained comparison and any candidate selected at diagnosis "
        "use parameters fitted before confirmation. These schedules belong to the "
        "public training set and have appeared in earlier development studies.</p>",
        _figure(root / "confirmation.png", curves, roles, targets, time_label),
        _table(
            ["Curve", "Candidate", *[f"{t} NMSE" for t in targets]],
            [
                [
                    role,
                    key,
                    *(
                        number(
                            records[key]
                            .get("panels", {})
                            .get("confirmation", {})
                            .get("by_target", {})
                            .get(t)
                        )
                        for t in targets
                    ),
                ]
                for key, role in roles.items()
            ],
        ),
        "<h2>Direction witnesses on confirmation events</h2>",
        "<p>Order zero denotes direct feedthrough. Higher orders describe the initial "
        "change in the modeled response to a driver step. The delayed-action check "
        "uses paths through the assigned memory. The total includes parallel paths. "
        "Response orders use the time units of the event.</p>",
        _table(
            [
                "Model",
                "Requirement",
                "Direction",
                "Event",
                time_label,
                "Order",
                "Path gain",
                "Total order",
                "Total gain",
                "Finding",
            ],
            _direction_rows(roles, records),
        ),
        _meal_effects(roles, records, rule),
        "<h2>Candidate decisions</h2>",
        _candidate_tables(summary["candidates"], roles),
        "<h2>Fitted equations for the displayed comparisons</h2>",
    ]
    for key, label in roles.items():
        m = records[key].get("model")
        if m:
            d = describe(m)
            equations = "\n".join(
                [*d["equations"].values(), *d["initializations"].values()]
            )
            sections.append(
                f"<details><summary>{escape(label)} · {escape(key)}</summary>"
                f"<pre>{escape(equations)}</pre></details>"
            )
    sections += [
        "<h2>Public training partitions</h2>",
        _table(
            ["Partition", "Events"],
            [[p, ", ".join(summary["split"][p])] for p in PARTITIONS],
        ),
        "<footer>"
        + link("summary.json", "Sealed decisions")
        + link("curves.json", "Scored trajectories")
        + link("confirmation.png", "PNG")
        + "</footer>",
    ]
    return _write(root, sections)


def _write(root: Path, sections: list[str]) -> Path:
    """Package the report for viewing independently of the checkout."""
    page = root / "REPORT.html"
    page.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>Fitted pathway direction and repair</title><style>{STYLE}</style>"
        "<main>" + "".join(sections) + "</main></html>",
        encoding="utf-8",
    )
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
