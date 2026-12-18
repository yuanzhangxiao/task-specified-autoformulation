"""Render a self-contained report from locked decisions and omitted-event scores."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import paired_levels
from scripts import forecast_decision, response_trials
from scripts.report_joint_rehearsal import _curves
from scripts.report_revision_rehearsal import STYLE, _detail, number, table

ROUTES = {"original": "Strict", "warning": "Warning", "abstain": "Abstain"}


def _read(root: Path) -> tuple[dict, dict, dict, dict]:
    """Check the study, decision lock and evaluation before reading any curves."""
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    scoring = sealed_read(root / "evaluation/plan.json")
    result = sealed_read(root / "assessment.json")
    cases = plan["construction"]["cases"]
    labels = {f"{k}/{f}" for k, v in cases.items() for f in v["splits"]}
    if (
        not plan["policy"]["training_only"]
        or not result["training_only"]
        or plan["artifact_sha256"] != lock["plan"]
        or lock["artifact_sha256"] != scoring["lock"]
        or scoring["artifact_sha256"] != result["evaluation"]
        or cases.keys() != result["cases"].keys()
        or labels != lock["choices"].keys()
    ):
        raise ValueError("Unbound training panel")
    folds = {}
    for name, case in cases.items():
        scores = result["cases"][name]
        if scores["folds"].keys() != case["splits"].keys() or case["splits"]["full"]:
            raise ValueError("Unexpected fold assignment")
        events = []
        folds[name] = {}
        for fold, omitted in case["splits"].items():
            if not all(k.replace("-", "_").isidentifier() for k in (name, fold)):
                raise ValueError("Invalid report label")
            key = f"{name}/{fold}"
            choice = sealed_read(root / key / "choice.json")
            outcome = sealed_read(root / "evaluation" / name / f"{fold}.json")
            info = scores["folds"][fold]
            if (
                choice["plan"] != lock["plan"]
                or choice["artifact_sha256"] != lock["choices"][key]
                or outcome["study"] != result["evaluation"]
                or outcome["choice"] != choice["artifact_sha256"]
                or outcome["artifact_sha256"] != info["evaluation"]
                or (outcome["review"] or {}).get("status") != info["review"]
                or choice["route"] != info["route"]
                or (choice["model"] is None) != (choice["route"] == "abstain")
                or choice["omitted"] != omitted
                or info["omitted"] != omitted
                or sorted(r["event"] for r in outcome["rows"]) != sorted(omitted)
                or any(r["route"] != choice["route"] for r in outcome["rows"])
            ):
                raise ValueError("Unbound forecast record")
            if "training_levels" in outcome and (
                fold != "full"
                or not choice.get("recovered")
                or sorted(r["event"] for r in outcome["training_levels"])
                != sorted(case["data"]["events"])
            ):
                raise ValueError("Unexpected training levels")
            events.extend(outcome["rows"])
            folds[name][fold] = choice, outcome
        summary = forecast_decision.summarize(
            events,
            folds[name]["full"][0]["model"] is not None,
            limit=plan["policy"]["limit"],
        )
        if (
            sorted(e["event"] for e in events) != sorted(case["data"]["events"])
            or summary != scores["decision"]
        ):
            raise ValueError("Forecast summary differs from event records")
    return plan, lock, result, folds


def _contrast(pair: dict, lines: dict[str, dict]) -> str:
    """Compare the same observed training pair throughout the response revision."""
    ref = lines["Parent"]
    x, y = ref["time"], ref["observed"]
    j = ref["peak_index"]
    end = min(len(x), max(4, 3 * j + 1))
    limits = [end, len(x)] if end < len(x) else [end]
    fig = Figure(figsize=(10.5, 3.3), constrained_layout=True)
    axes = fig.subplots(1, len(limits), squeeze=False)[0]
    styles = [("#89888c", ":"), ("#b15a12", "--"), ("#007568", "-.")]
    for ax, stop in zip(axes, limits, strict=True):
        ax.axhline(0, lw=0.8, color="#b5b8be")
        ax.axvline(x[j], lw=0.9, color="#8b949f", ls=":")
        ax.plot(x[:stop], y[:stop], color="#15253a", lw=3, label="Observed")
        for label, (color, style) in zip(lines, styles, strict=False):
            t = lines[label]
            if t["time"] != x or t["observed"] != y or t["peak_index"] != j:
                raise ValueError("Mismatched training contrast")
            ax.plot(x[:stop], t["predicted"][:stop], color=color, ls=style, label=label)
        ax.set_xlabel("Time on supplied grid")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Difference in " + pair["target"])
    axes[0].legend(frameon=False, fontsize=9)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    image = base64.b64encode(buf.getvalue()).decode()
    label = (
        f"{pair['on']} minus {pair['off']} · {pair['driver']} · "
        f"Observed {pair['target']} difference at time {x[j]:g} was {y[j]:.5g}."
    )
    if pair.get("changed_auxiliaries"):
        label += (
            " Other signals changed too ("
            + ", ".join(pair["changed_auxiliaries"])
            + ")."
        )
    return (
        f"<figure><figcaption>{escape(label)}</figcaption>"
        f'<img alt="Matched training contrast" src="data:image/png;base64,{image}">'
        + table(
            ["Training fit", "At observed extreme", "Relative waveform RMSE"],
            [
                [name, number(t["predicted"][j]), number(t["relative_rmse"])]
                for name, t in lines.items()
            ],
        )
        + "</figure>"
    )


def _effects(effects: list[dict]) -> str:
    """Show absolute model changes as well as retained fractions."""
    if not effects:
        return ""
    return (
        "<h4>Conditional input removal</h4>"
        "<p>Each peak measures how far the input moves the simulated target in "
        "the indicated direction. The comparison sets that input to zero and "
        "keeps the other supplied signals fixed. A high fraction "
        "can preserve a small effect. This check cannot establish a causal effect "
        "from observations.</p>"
        + table(
            [
                "Input",
                "Target",
                "Event",
                "Direction",
                "Restricted peak",
                "Refit peak",
                "Retained",
            ],
            [
                [
                    e["driver"],
                    e["target"],
                    e["event"],
                    {1: "Increase", -1: "Decrease"}[e["sign"]],
                    number(e["reference"]),
                    number(e["retained"]),
                    "—" if e["ratio"] is None else f"{e['ratio']:.2%}",
                ]
                for e in effects
            ],
        )
    )


def _declined(trials: dict) -> str:
    """Keep missing evidence distinct from an unsuccessful restricted fit."""
    rows = []
    for name, trial in trials.items():
        if trial.get("skip"):
            rows.append([name, "—", "—", "—", trial["skip"]])
            continue
        for arm in trial["arms"]:
            i = arm.get("best")
            shot = arm["starts"][i] if i is not None else {}
            reasons = {r for s in arm.get("starts", []) for r in s["reasons"]}
            if not arm.get("agreement"):
                reasons.add("unconfirmed starts")
            rows.append(
                [
                    name,
                    arm["name"],
                    number(trial["pair"]["observed"]),
                    number(shot.get("trace", {}).get("at_peak")),
                    arm.get("skip") or ", ".join(sorted(reasons)) or "No nomination",
                ]
            )
    if not rows:
        return ""
    return table(
        ["Parent", "Restricted arm", "Observed extreme", "Fit there", "Reason"], rows
    )


def _revision(choice: dict) -> str:
    """Display the locked nomination and distinguish rejected fits from forecasts."""
    check = choice.get("confirmation")
    if not check:
        return _declined(choice.get("trials", {}))
    name, form = check["parent"], check["form"]
    trial = choice["trials"][name]
    (arm,) = [a for a in trial["arms"] if a["name"] == form and a.get("passed")]
    picked = arm["starts"][arm["best"]]
    lines = {"Parent": trial["reference"], "Restricted": picked["trace"]}
    if check.get("trace"):
        lines["Refit"] = check["trace"]
    status = check.get("status") or check["row"]["action"]
    text = " · ".join(
        str(k).replace("_", " ")
        for k in (status, check.get("action"), *check["reasons"])
        if k
    )
    parts = [
        f"<h3>Training response · {escape(name)} / {escape(form)}</h3>",
        f"<p>{escape(text)}</p>",
        _contrast(trial["pair"], lines),
    ]
    if response := check.get("response"):
        if any(
            response[k] != trial["pair"][k]
            for k in ("driver", "target", "on", "off", "start")
        ):
            raise ValueError("Changed response identity")
        parts.append(
            table(
                ["Response", "First reversal time", "Half-height time after peak"],
                [
                    [
                        label,
                        number(response[key + "_reversal_time"]),
                        number(response[key + "_half_time"]),
                    ]
                    for key, label in (("observed", "Observed"), ("predicted", "Refit"))
                ],
            )
        )
    stages = check.get("stages", [])
    if stages:
        calls = sum(stage["calls"] for stage in stages)
        parts.append(
            f"<h4>Independent starts · {calls:,} search calls</h4>"
            "<p>Both starts must reach verified solutions on the same grid, "
            "agree on training error and objective, and pass both the parent "
            "and restricted fit safeguards.</p>"
        )
        parts.append(
            table(
                [
                    "RK4 steps",
                    "Start",
                    "Calls",
                    "Training NMSE",
                    "Terminal",
                    "Violations",
                    "Pair agrees",
                ],
                [
                    [
                        stage["steps"],
                        a["start"],
                        a.get("calls", "—"),
                        number(a.get("training_nmse")),
                        "Yes" if a["terminal_matches"] else "No",
                        ", ".join(a["violations"]) or "—",
                        "Yes" if stage["agreement"] else "No",
                    ]
                    for stage in stages
                    for a in stage["attempts"]
                ],
            )
        )
    parts.append(_effects(check.get("effects", [])))
    if check.get("persistent"):
        points = table(
            ["Event", "Target", "Feature", "Time", "Observed", "Predicted"],
            [
                [
                    p["trajectory_id"],
                    p["target"],
                    p["kind"],
                    number(p["time"]),
                    number(p["observed"]),
                    number(p["predicted"]),
                ]
                for p in check["persistent"]
            ],
        )
        parts.append(
            f"<details><summary>Recurring training errors</summary>{points}</details>"
        )
    return "".join(parts)


def _levels(choice: dict, curves: list[dict]) -> str:
    """Expose shared biases that cancel in the paired response."""
    check = choice["confirmation"]
    pair = choice["trials"][check["parent"]]["pair"]
    rows = [r | {"trajectory_id": r["event"]} for r in curves]
    if response_trials._trace(rows, pair) != check["trace"]:
        raise ValueError("Training levels do not reproduce the protected difference")
    diagnostics = paired_levels.assess(rows, pair)
    names = [pair["off"], pair["on"]]
    target = pair["target"]
    by_id = {r["event"]: r for r in rows}
    last = []
    for name in names:
        row = by_id[name]
        observed = row["observed"][target][-1]
        fitted = row["predicted"][target][-1]
        last.append(
            [
                name,
                target,
                number(row["time"][-1]),
                number(observed),
                number(fitted),
                number(fitted - observed),
            ]
        )
    parts = [
        f"<h4>All outputs at the largest observed {escape(target)} difference "
        f"(time {number(pair['peak_time'])})</h4>",
        "<p>Differences use the same two schedules for every output. Level RMSE "
        "uses both individual curves. Difference RMSE uses their subtraction. "
        "Both start when the input changes and use the units of each output. "
        "These diagnostics have no role in selection.</p>",
        table(
            [
                "Target",
                "Observed difference",
                "Fitted difference",
                "Level RMSE",
                "Difference RMSE",
            ],
            [
                [
                    name,
                    number(d["observed_at_focal_peak"]),
                    number(d["predicted_at_focal_peak"]),
                    number(d["level_rmse"]),
                    number(d["change_rmse"]),
                ]
                for name, d in diagnostics.items()
            ],
        ),
        "<h4>Individual levels at the last observation</h4>",
        "<p>Both schedules were used for fitting. A shared error in their levels "
        "can cancel when the two curves are subtracted.</p>",
        table(["Event", "Target", "Time", "Observed", "Fitted", "Error"], last),
        _curves(
            [by_id[k] for k in names],
            "Schedules used in the comparison",
            "fitted levels",
        ),
    ]
    others = [r for r in rows if r["event"] not in names]
    if others:
        parts.append("<details><summary>Other fitted training trajectories</summary>")
        for i in range(0, len(others), 4):
            parts.append(_curves(others[i : i + 4], "Training events", "fitted levels"))
        parts.append("</details>")
    return "".join(parts)


def _section(name: str, folds: dict) -> str:
    """Keep withheld forecasts and fitting evidence in separate panels."""
    rows, plots, fits = [], [], []
    for fold, (choice, outcome) in folds.items():
        issued = [r for r in outcome["rows"] if r["status"] == "forecast"]
        rows.append(
            [
                fold,
                ", ".join(choice["omitted"]) or "All training events",
                ROUTES[choice["route"]],
                (outcome["review"] or {}).get("status", "—"),
                (choice.get("reason") or "—").replace("_", " "),
            ]
        )
        if outcome["rows"] and choice["model"]:
            losses = table(
                ["Omitted event", "Status", "NMSE", "Missed extrema"],
                [
                    [
                        r["event"],
                        r.get("reason") or r["status"],
                        number(r.get("nmse")),
                        len(r["misses"]) if "misses" in r else "—",
                    ]
                    for r in outcome["rows"]
                ],
            )
            curves = _curves(issued, fold, "forecasts") if issued else ""
            plots.append(
                f"<details><summary>{escape(fold)} · Omitted events</summary>"
                f"{losses}{curves}</details>"
            )
        revision = _revision(choice)
        if "training_levels" in outcome:
            revision += _levels(choice, outcome["training_levels"])
        if revision:
            fits.append(
                f"<details{' open' if fold == 'full' else ''}>"
                f"<summary>{escape(fold)} · In-sample revision</summary>"
                f"{revision}</details>"
            )
        if fold == "full" and choice["model"]:
            model = choice["model"]
            fits.append(
                _detail(
                    "All-training equations and independent review",
                    {
                        "equations": model["spec"]["formula"]["equations"],
                        "initializers": model["spec"]["formula"]["initializers"],
                        "parameters": model["fit"]["parameters"],
                        "review": outcome["review"],
                    },
                )
            )
    return (
        f"<h2>{escape(name)}</h2>"
        + table(["Fit", "Omitted events", "Route", "Pathway review", "Reason"], rows)
        + "".join(plots + fits)
    )


def render(root: Path) -> Path:
    """Write one offline page only after checking every fold and score."""
    plan, lock, result, folds = _read(root)
    overview = []
    for name, case in result["cases"].items():
        d = case["decision"]
        overview.append(
            [
                name,
                f"{d['forecasted']}/{d['expected']}",
                d["forecasted"] - d["warnings"],
                d["warnings"],
                number(d["nmse"]),
                number(d["issued"]["nmse"]),
                ROUTES[case["folds"]["full"]["route"]],
                "Pass" if d["passed"] else "Withheld",
            ]
        )
    headers = [
        "Task",
        "Coverage",
        "Strict",
        "Warning",
        "Panel NMSE",
        "Issued NMSE",
        "All-training fit",
        "Decision",
    ]
    sections = "".join(_section(k, v) for k, v in folds.items())
    mode = "protected" if plan["policy"].get("protected") else "response"
    path = root / "REPORT.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whole-event forecasts and {mode} refits</title><style>{STYLE}
td{{font-variant-numeric:tabular-nums}}footer{{overflow-wrap:anywhere;margin-top:3em}}
</style><body>
<header>PHASE C &nbsp; / &nbsp; TRAINING DATA ONLY</header>
<h1>Whole-event forecasts and {mode} refits</h1>
<p>Each fold locks a model or abstains before scoring the omitted trajectories.
Validation and test data stayed closed. Passing requires complete coverage, an
all-training model and panel NMSE at most {plan["policy"]["limit"]:g}.</p>
{table(headers, overview)}
<p>Panel NMSE averages equally over targets and events after initialization.
It stays blank when forecasts are missing. Issued NMSE describes only successful
forecasts. A warning flags a recurring training error. Independent pathway review
follows selection.</p>
<p>In-sample differences compare two measured trajectories. Relative waveform
RMSE divides the difference error by the RMS of the observed difference.
Restricted fits can propose a refit but cannot issue forecasts.</p>
{sections}
<footer>Decision lock · {lock["artifact_sha256"]}</footer></body></html>""")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
