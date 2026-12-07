"""Report a public-input pipeline rehearsal from its sealed result receipts."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table


def _lines(value: object) -> str:
    """Display nested descriptions without losing equation or initialization names."""
    if isinstance(value, dict):
        return "\n".join(
            v if isinstance(v, str) and "=" in v else f"{key} = {_lines(v)}"
            for key, v in value.items()
        )
    if isinstance(value, list):
        return "\n".join(_lines(v) for v in value)
    return "" if value is None else str(value)


def _status(primary: str | None, diagnostic: str | None) -> str:
    if primary:
        return f"Primary forecast: {primary}"
    if diagnostic:
        return f"Abstained. Diagnostic forecast: {diagnostic}"
    return "Abstained without a diagnostic forecast."


def verify_curves(training: dict, development: dict) -> None:
    """Check event and per-target score identities for every displayed trajectory."""
    targets = training["contract"]["targets"]
    scales = development.get("scales", training["scales"])
    if not all(np.isfinite(scales[k]) and scales[k] > 0 for k in targets):
        raise ValueError("Expected positive fitting scales")
    primary = development["primary"]
    curves, scores = development["curves"], development["scores"]
    for event, row in curves.items():
        if not re.fullmatch(r"val_[0-9]+", event):
            raise ValueError("Expected only validation event IDs")
        t = np.asarray(row["time"])
        if (
            t.ndim != 1
            or len(t) < 2
            or not np.isfinite(t).all()
            or min(np.diff(t)) <= 0
        ):
            raise ValueError("Expected an increasing finite validation time grid")
        if set(row["observed"]) != set(targets):
            raise ValueError("Public observed target names differ")
        if primary and primary not in row["predictions"]:
            raise ValueError("Primary forecast incomplete on validation")
        for model, predicted in row["predictions"].items():
            if set(predicted) != set(targets):
                raise ValueError("Forecast missing a declared target")
            result = scores[model]["events"][event]
            replayed = []
            for k in targets:
                y, p = np.asarray(row["observed"][k]), np.asarray(predicted[k])
                if y.shape != t.shape or p.shape != t.shape:
                    raise ValueError("Forecast and observation grids differ")
                loss = np.mean(((p - y) / scales[k]) ** 2)
                if not np.isfinite(loss) or not np.isclose(
                    loss, result["targets"][k]["nmse"], rtol=1e-9, atol=1e-12
                ):
                    raise ValueError(
                        "Validation curves disagree with saved target NMSE"
                    )
                replayed.append(loss)
            if not np.isclose(np.mean(replayed), result["mean"], rtol=1e-9, atol=1e-12):
                raise ValueError("Validation curves disagree with saved event NMSE")
    for key, result in scores.items():
        if result.get("mean") is None:
            continue
        if not curves or any(key not in row["predictions"] for row in curves.values()):
            raise ValueError("A scored mean requires every validation event")
        for target in targets:
            mean = np.mean(
                [result["events"][e]["targets"][target]["nmse"] for e in curves]
            )
            if not np.isclose(mean, result["by_target"][target], rtol=1e-9, atol=1e-12):
                raise ValueError("Saved validation target mean differs")
        if not np.isclose(
            np.mean(list(result["by_target"].values())),
            result["mean"],
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("Saved validation mean differs")


def _figure(path: Path, training: dict, development: dict) -> str:
    """Plot all validation events in the same units for each observed target."""
    curves = development["curves"]
    if not curves:
        return ""
    targets, units = (training["contract"][key] for key in ("targets", "units"))
    models = {
        k: label
        for k, label in (
            (development.get("diagnostic"), "Diagnostic"),
            (development.get("primary"), "Primary"),
        )
        if k
    }
    if not models:
        return "<p>No fitted candidate was available to plot.</p>"
    n = len(curves)
    fig = Figure(figsize=(3.3 * n, 2.25 * len(targets) + 0.6), layout="constrained")
    axes = fig.subplots(len(targets), n, sharex="col", sharey="row", squeeze=False)
    for col, (event, row) in enumerate(sorted(curves.items())):
        for i, target in enumerate(targets):
            ax = axes[i, col]
            ax.plot(
                row["time"],
                row["observed"][target],
                label="Measured",
                color="#262528",
                linewidth=1.8,
            )
            for model, label in models.items():
                if model in row["predictions"]:
                    color = "#087a8c" if label == "Primary" else "#b04b32"
                    ax.plot(
                        row["time"],
                        row["predictions"][model][target],
                        label=label,
                        color=color,
                        linestyle="--",
                        linewidth=1.5,
                    )
            if i == 0:
                ax.set_title(event, fontsize=10)
            if i == len(targets) - 1:
                ax.set_xlabel("Time")
            if col == 0:
                ax.set_ylabel(
                    f"{target} ({units[target]})" if units.get(target) else target
                )
            ax.grid(axis="y", color="0.87", linewidth=0.5)
    labels = {}
    for ax in axes.flat:
        handles, names = ax.get_legend_handles_labels()
        labels.update(zip(names, handles, strict=True))
    fig.legend(
        labels.values(),
        labels.keys(),
        loc="outside upper center",
        ncols=len(labels),
        frameon=False,
    )
    fig.savefig(path, dpi=135)
    return (
        f"<figure><img src='{path.name}' "
        "alt='Measured and forecast validation trajectories'></figure>"
    )


def _task(root: Path, name: str, training: dict, development: dict) -> str:
    verify_curves(training, development)
    primary, diagnostic = (development.get(k) for k in ("primary", "diagnostic"))
    rows = training["rows"]
    roster = _table(
        [
            "Candidate",
            "Stage",
            "Parameters",
            "Fitting NMSE",
            "Confirmation NMSE",
            "Training admission",
        ],
        [
            [
                k,
                r.get("stage"),
                r.get("description", {}).get("parameter_count", "—"),
                number(r.get("fit", {}).get("mean")),
                number(r.get("confirmation", {}).get("mean")),
                "Eligible"
                if r.get("admission", {}).get("eligible")
                else _lines(r.get("admission", {}).get("reasons"))
                or r.get("status", "Unavailable"),
            ]
            for k, r in rows.items()
        ],
    )
    targets = training["contract"]["targets"]
    scores = development["scores"]
    performance = _table(
        [
            "Candidate",
            "Status",
            "Mean NMSE",
            *targets,
            "Shape misses / checks",
            "Hard forecast issues",
        ],
        [
            [
                k,
                "Primary"
                if k == primary
                else "Diagnostic"
                if k == diagnostic
                else "Compared",
                number(s.get("mean")),
                *(number(s.get("by_target", {}).get(t)) for t in targets),
                f"{s['shape_failures']} / {s['shape_checks']}"
                if "shape_checks" in s
                else "—",
                len(s.get("hard_issues", [])),
            ]
            for k, s in scores.items()
        ],
    )
    model_text = []
    for key in dict.fromkeys([x for x in (primary, diagnostic) if x]):
        final = development.get("descriptions", {}).get(key)
        desc = final or rows[key].get("description", {})
        heading = "Final fitted equations" if final else "Training equations"
        body = "\n".join(
            _lines(desc.get(k)) for k in ("equations", "initializations")
        ).strip()
        model_text.append(
            f"<h3>{heading} · {escape(key)}</h3><pre>{escape(body)}</pre>"
        )
        structure = training.get("refits", {}).get(key, {}).get("structure", {})
        claims = [
            [
                r["text"],
                r["assessment"].replace("_", " "),
                "; ".join(
                    f"{p['source']} → {p['target']}: {p['status'].replace('_', ' ')}"
                    for p in r["path_evidence"]
                )
                or "No executable path test applies",
            ]
            for r in structure.get("mechanisms", [])
        ]
        if claims:
            model_text.append(
                _table(["Public requirement", "Assessment", "Path"], claims)
            )
        score = scores[key]
        if score.get("hard_issues"):
            issues = [" · ".join(map(str, issue)) for issue in score["hard_issues"]]
            model_text.append(
                "<p>Hard forecast issues: " + escape(", ".join(issues)) + ".</p>"
            )
    decision = escape(
        json.dumps(development.get("decisions", {}), indent=2, ensure_ascii=False)
    )
    detail = training.get("diagnosis", {})
    diagnosis = ", ".join(
        f"{key} = {detail[key]}"
        for key in ("status", "target", "feature")
        if detail.get(key)
    )
    counts = ", ".join(f"{len(v)} {escape(k)}" for k, v in training["split"].items())
    chart = _figure(root / (name + "-validation.png"), training, development)
    return (
        f"<section><h2>{escape(name)}</h2>"
        f"<p><b>{escape(_status(primary, diagnostic))}</b></p>"
        f"<p>Training events: {counts}. "
        f"Validation events: {len(development['curves'])}.</p>{performance}{chart}"
        f"<p>Parent chosen from training: {escape(training.get('parent') or 'none')}. "
        f"Revision diagnosis: {escape(diagnosis or 'none')}.</p>"
        f"{''.join(model_text)}<h3>Training candidate roster</h3>{roster}"
        "<details><summary>Selection and mechanism records</summary>"
        f"<pre>{decision}</pre></details>"
        f"<p>{link(name + '/training.json', 'Training receipt')} · "
        f"{link(name + '/development.json', 'Development receipt')}</p></section>"
    )


def render(root: Path) -> Path:
    """Use only the two public rehearsal result folders and their signed summary."""
    summary = sealed_read(root / "summary.json")
    if summary.get("test_data_opened") is not False:
        raise ValueError("Expected a public development rehearsal")
    plan = sealed_read(root / "plan.json")
    settings = plan["settings"]
    tasks = []
    for name in ("cstr-hard", "t2-easy"):
        training, development = (
            sealed_read(root / name / f"{part}.json")
            for part in ("training", "development")
        )
        if (
            training["plan"] != plan["artifact_sha256"]
            or development["training"] != training["artifact_sha256"]
            or summary["tasks"][name]["development"] != development["artifact_sha256"]
        ):
            raise ValueError("Study decisions reference different receipts")
        tasks.append(_task(root, name, training, development))
    policy = _table(
        ["Rule", "Registered setting"],
        [
            [k.capitalize(), settings[k]]
            for k in (
                "constructor",
                "revision_rule",
                "admission",
                "primary",
                "diagnostic",
            )
        ],
    )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        "<title>Public freeze rehearsal</title>"
        f"<style>{STYLE}</style><main><h1>Public freeze rehearsal</h1>"
        "<p>Forecast error is averaged equally across targets and complete events, "
        "using each target scale from the fitting events. A diagnostic forecast "
        "illustrates what a candidate predicts. Only a primary forecast counts "
        "as a returned model. Both public validation panels have appeared in previous "
        "development studies.</p>"
        + "".join(tasks)
        + f"<h2>Registered construction and selection rules</h2>{policy}"
        + f"<footer>{link('summary.json', 'Sealed summary')}</footer></main></html>"
    )
    path = root / "REPORT.html"
    path.write_text(page)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
