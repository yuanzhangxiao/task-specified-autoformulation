"""Render the sealed assessment without reranking provisional fits."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import audit_integrated_contrasts, run_joint_rehearsal
from scripts.report_revision_rehearsal import STYLE, _detail, _figure, number, table


def _curves(rows: list[dict], title: str, predicted: str) -> str:
    """One row per event with an independent vertical axis for each measured target."""
    targets = sorted(rows[0]["observed"])
    fig = Figure(figsize=(10.8, 2.45 * len(rows)), constrained_layout=True)
    axes = fig.subplots(len(rows), len(targets), squeeze=False)
    for i, row in enumerate(rows):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            ax.plot(row["time"], row["observed"][target], color="#1c2f4a", lw=2.8)
            ax.plot(
                row["time"], row["predicted"][target], color="#d05b21", lw=1.8, ls="--"
            )
            ax.set_title(f"{row['event']}  ·  {target}", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", alpha=0.2)
            if i + 1 == len(rows):
                ax.set_xlabel("Time on supplied grid", fontsize=9)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=125)
    img = base64.b64encode(buffer.getvalue()).decode()
    return (
        f"<figure><figcaption>{escape(title)} · Solid navy shows observations. "
        f"Dashed orange shows {escape(predicted)}.</figcaption>"
        f'<img alt="{escape(title)}" src="data:image/png;base64,{img}"></figure>'
    )


def _read(root: Path, task: str, case: dict, source: str):
    """Check the full chain before showing any trajectories or decisions."""
    rows, decisions = [], {}
    for fold, detail in case["folds"].items():
        record = sealed_read(root / "evaluation" / task / f"{fold}.json")
        decision = sealed_read(root / task / fold / "decision.json")
        if (
            record["upstream"] != source
            or record["artifact_sha256"] != detail["assessment"]
            or decision["artifact_sha256"] != record["decision"]
            or sorted(p["event"] for p in record["predictions"])
            != sorted(detail["omitted"])
        ):
            raise ValueError("Inconsistent report inputs")
        decisions[fold] = decision
        rows.extend(record["predictions"])
    return rows, decisions


def _folds(case: dict, decisions: dict) -> str:
    rows = []
    for fold, info in case["folds"].items():
        diagnostic = []
        for branch in decisions[fold].get("branches", []):
            parent = branch["parent"]
            label = parent["id"] + " " + parent["action"].replace("_", " ")
            if branch["trials"]:
                label += f" ({len(branch['trials'])} trials)"
            diagnostic.append(label)
        rows.append(
            [
                fold,
                ", ".join(info["omitted"]) or "None",
                " · ".join(diagnostic) or (info["reason"] or "—").replace("_", " "),
                info["model"] or "Abstain",
                number(info["training_nmse"]),
                info["work"]["search_calls"],
            ]
        )
    return table(
        [
            "Fit",
            "Omitted events",
            "Initial decisions",
            "Selected",
            "Fit NMSE",
            "Search calls",
        ],
        rows,
    )


def _responses(folder, decision, series, formulas) -> str:
    """Display the training pairs used for construction, including other changes."""
    if not series:
        return ""
    intake = sealed_read(folder / "intake.json")
    menu = sealed_read(folder / "menu.json")
    roster = sealed_read(folder / "roster.json")["result"]
    if menu["artifact_sha256"] != decision["menu"] or menu["roster"] != content_hash(
        [intake["artifact_sha256"], roster]
    ):
        raise ValueError("Unbound training evidence")
    plots = []
    for driver, paths in intake["screen"]["evidence"]["pathways"].items():
        for path in paths.values():
            witness = path["excluded"].get("independent")
            if witness:
                plots.append(_figure(driver, witness, series))
    for meta in roster["provenance"]:
        if meta["origin"] == "tentative_response":
            trial = meta["contrast"]
            plots.append(
                "<p>Other signals also varied. The added input is "
                "a hypothesis and its contribution remains uncertain.</p>"
                + _figure(trial["driver"], trial["witness"], series)
            )
    return (
        "<h3>Training differences behind the proposed paths</h3>"
        "<p>These are in-sample comparisons for the initial candidates. "
        "Each vertical line marks the sample used to propose a path.</p>"
        + "".join(plots)
        + _detail("Provisional parent equations and coefficients", formulas)
    )


def _diagnostics(folder: Path, decision: dict) -> str:
    """Show the largest remaining in-sample discrepancies of the original candidates."""
    audit = audit_integrated_contrasts.audit(folder)
    if not decision.get("branches"):
        return _detail("Reason for early abstention", audit)
    rows, gallery = [], []
    series, formulas = {}, {}
    for branch in decision["branches"]:
        for entry in [branch["parent"], *branch["trials"]]:
            name = entry["id"]
            scores = audit["graphs"][name]
            matches = (
                f"{scores['matched']}/{scores['assessed']}"
                if scores["assessed"]
                else "—"
            )
            reasons = sorted(
                set(entry.get("audit", {}).get("reasons", []))
                | set(entry["reasons"])
                | set(entry["admission"])
            )
            rows.append(
                [
                    name,
                    entry.get("name", "parent"),
                    number(entry["nmse"]),
                    entry["recovery"],
                    matches,
                    entry["action"].replace("_", " "),
                    " · ".join(reasons),
                ]
            )
        parent = branch["parent"]
        name = parent["id"]
        original = sealed_read(folder / "fits" / f"{name}.json")["result"]
        retry = sealed_read(folder / "recovery" / f"{name}.json")["result"]
        if (
            content_hash(original) != parent["original_sha256"]
            or content_hash(retry) != parent["recovery_sha256"]
        ):
            raise ValueError("Unbound fit")
        fit = retry["result"] if retry["status"] == "recovered" else original
        if not fit["curves"] or decision["status"] == "selected":
            continue
        scales = fit["fit"]["scales"]

        series[name] = {r["trajectory_id"]: r for r in fit["curves"]}
        spec = sealed_read(folder / "roster.json")["result"]["candidates"][
            int(name[1:])
        ]
        if content_hash(spec) != parent["spec_sha256"]:
            raise ValueError("Unbound parent")
        formulas[name] = spec["formula"] | {"parameters": fit["fit"]["parameters"]}

        def error(curve, scales=scales):
            return max(
                abs(a - b) / scales[k]
                for k in scales
                for a, b in zip(
                    curve["observed"][k], curve["predicted"][k], strict=True
                )
            )

        curves = sorted(fit["curves"], key=error, reverse=True)[:2]
        gallery.append(
            _curves(
                [dict(c, event=c["trajectory_id"]) for c in curves],
                f"{name} · Largest standardized point errors in fitting",
                "a provisional in-sample fit",
            )
        )
    return (
        "<h3>All training events together</h3><p>Each row is a candidate before "
        "the final choice."
        "The contrasts column counts matches in direction and magnitude among "
        "isolated input changes."
        "A dash means no such comparison was scored. The contrast count is "
        "diagnostic.</p>"
        + table(
            ["ID", "Edit", "Fit NMSE", "Retry", "Contrasts", "Action", "Evidence"], rows
        )
        + _responses(folder, decision, series, formulas)
        + "".join(gallery)
        + _detail("Measured differences and assumptions", audit)
    )


def _forecasts(rows: list[dict], cv: dict) -> str:
    valid = sorted(
        (r for r in rows if r["status"] == "forecast"), key=lambda r: -r["nmse"]
    )
    if not valid:
        return "<p>No forecast was issued for any omitted event.</p>"
    title = (
        "Omitted events with the largest forecast errors"
        if len(valid) > 2
        else "Omitted events"
    )
    parts = [
        table(
            ["Target", "Forecast NMSE", "Initial value carried forward"],
            [
                [k, number(n), number(cv["persistence"][k])]
                for k, n in cv["per_target"].items()
            ],
        ),
        _curves(valid[:2], title, "the forecast"),
        "<details><summary>Events and forecast errors</summary>",
        table(
            ["Event", "Status", "NMSE", "Details"],
            [
                [r["event"], r["status"], number(r.get("nmse")), r.get("reason", "")]
                for r in valid + [r for r in rows if r["status"] != "forecast"]
            ],
        ),
    ]
    for i in range(2, len(valid), 3):
        parts.append(
            _curves(valid[i : i + 3], "Additional omitted events", "the forecast")
        )
    return "".join(parts) + "</details>"


def render(root: Path) -> Path:
    """Generate a standalone HTML report from a locked training-only run."""
    report = sealed_read(root / "assessment.json")
    plan = sealed_read(root / "plan.json")
    complete = sealed_read(root / "completed.json")
    pin = sealed_read(root / "evaluation" / "plan.json")
    if (
        not report["training_only"]
        or complete["plan"] != plan["artifact_sha256"]
        or pin["completed"] != complete["artifact_sha256"]
        or report["evaluation"] != pin["artifact_sha256"]
        or report["cases"].keys() != plan["cases"].keys()
    ):
        raise ValueError("Wrong assessment")
    review = None
    if (root / "review.json").exists():
        review = sealed_read(root / "review.json")
        if review["assessment"] != report["artifact_sha256"]:
            raise ValueError("Review references a different assessment")
    overview, sections = [], []
    for task, case in report["cases"].items():
        rows, decisions = _read(root, task, case, report["evaluation"])
        status = "Conditional forecast" if case["recommended_model"] else "Abstain"
        cv = case["forecast_review"]
        overview.append(
            [
                task,
                case["folds"]["full"]["model"] or "—",
                f"{cv['forecasted']}/{cv['expected']}",
                number(cv["nmse"]),
                number(cv["worst_nmse"]),
                number(case["minimum_complete_rms_allowance_sd"]),
                status,
            ]
        )
        sections.append(f"<h2>{escape(task)} · {status}</h2>")
        if case["reasons"]:
            sections.append(
                "<p>" + escape(" · ".join(case["reasons"]).replace("_", " ")) + "</p>"
            )
        sections.extend([_folds(case, decisions), _forecasts(rows, cv)])
        if review:
            checks = {
                fold: review["exports"][f"{task}/{fold}"]
                for fold, info in case["folds"].items()
                if info["status"] == "selected"
            }
            if checks:
                verified = sum(c["status"] == "verified" for c in checks.values())
                unavailable = sum(c["status"] == "unavailable" for c in checks.values())
                failed = sum(c["status"] == "failed" for c in checks.values())
                sections.append(
                    f"<p>{verified}/{len(checks)} exports passed the independent "
                    "mechanism checks applied after selection. "
                    f"Failed {failed} · Unavailable {unavailable}</p>"
                    + _detail("Independent checks on frozen models", checks)
                )
        evidence = case["all_training"]
        if evidence["hypothesis"]:
            sections.append(
                _detail(
                    "All-training equations, coefficients and active routes",
                    evidence["hypothesis"],
                )
            )
        sections.append(
            _detail(
                "Input requirements and response evidence", evidence.get("inputs", {})
            )
        )
        sections.append(_diagnostics(root / task / "full", decisions["full"]))
    threshold = plan["policy"]["forecast"]["mean_nmse_at_most"]
    page = [
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport "
        "content='width=device-width, initial-scale=1'>",
        "<title>Which models can forecast a new event?</title><style>",
        STYLE,
        "</style><body><header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header>",
        "<h1>Which models can forecast a new event?</h1>",
        "<p>Four folds rebuild the whole pipeline. Each event is omitted once. "
        "A separate fit on all training events supplies the possible final "
        "equation. All decisions were locked before scoring. Official "
        "validation and test events stayed closed.</p>",
        table(
            [
                "Task",
                "Full fit",
                "Forecasts",
                "Mean NMSE",
                "Worst NMSE",
                "RMS / SD",
                "Decision",
            ],
            overview,
        ),
        "<p>Errors describe issued forecasts only. The last error column gives "
        "the smallest normalized RMS allowance that would cover the mean on a "
        "complete panel. A dash indicates missing evidence. Missing predictions "
        "always prevent a recommendation.</p>",
        "<p>Each event and target gets equal weight. After time zero the mean "
        "squared error is divided by that target's fitting variance. The "
        f"predeclared mean limit was {threshold:g}. Each target must also match "
        "or beat holding its initial value constant on average, with a strict "
        "gain on at least one target. The all-training fit must qualify "
        "independently.</p>",
        *sections,
        _detail("Policy fixed before construction", plan["policy"]),
        f"<p>Assessment SHA256 <code>{report['artifact_sha256']}</code></p>"
        "</body></html>",
    ]
    path = root / "REPORT.html"
    path.write_text("".join(page), encoding="utf-8")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run_joint_rehearsal.ROOT)
    print(render(cli.parse_args().root))
