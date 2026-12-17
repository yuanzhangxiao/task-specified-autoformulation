"""Show the sealed training panel and distinguish restricted fits from forecasts."""

from __future__ import annotations

import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_joint_rehearsal import _curves
from scripts.report_revision_rehearsal import STYLE, _detail, number, table

TITLES = {
    "unchanged": "Gains only",
    "direct": "Immediate",
    "filtered": "Filtered",
    "both": "Combined",
}


def _figure(trace: dict, lines: dict, target: str, path: Path) -> str:
    """Display the early response and its full continuation on separate axes."""
    fig = Figure(figsize=(11, 3.7), constrained_layout=True)
    x = trace["time"]
    j = trace["peak_index"]
    width = min(len(x), max(4, 3 * j + 1))
    axes = fig.subplots(1, 2) if width < len(x) else [fig.subplots()]
    colors = ["#89888c", "#bc7e13", "#bb4034", "#6761b3", "#048375", "#2155ab"]
    styles = [":", "--", "-.", "--", "-", ":"]
    for ax, end in zip(axes, [width, len(x)], strict=len(axes) == 2):
        ax.axhline(0, lw=0.8, color="#b5b8be")
        ax.axvline(x[j], lw=0.9, color="#8b949f", ls=":")
        ax.plot(
            x[:end], trace["observed"][:end], color="#15253a", lw=3.6, label="Observed"
        )
        for i, (label, t) in enumerate(lines.items()):
            if x != t["time"] or t["observed"] != trace["observed"]:
                raise ValueError("Mismatched response comparison")
            ax.plot(
                x[:end],
                t["predicted"][:end],
                lw=2,
                color=colors[i],
                ls=styles[i],
                label=label,
            )
        ax.set_xlabel("Time on supplied grid")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Difference in {target}")
    axes[0].legend(
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4, fontsize=9, frameon=False
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    path.write_bytes(buf.getvalue())
    return (
        '<img alt="Fitted training differences" src="data:image/png;base64,'
        + base64.b64encode(buf.getvalue()).decode()
        + '">'
    )


def _effects(trial: dict, path: Path) -> str:
    if trial.get("skip"):
        return f"<p>{escape(trial['skip'])}</p>"
    pair = trial["pair"]
    trace = trial["reference"]
    lines = {"Parent": trace}

    def row(title, t, replay, nmse):
        return [
            title,
            *[
                number(t.get(field))
                for field in ("at_peak", "rise_rmse", "recovery_rmse", "relative_rmse")
            ],
            number(nmse),
            replay,
        ]

    rows = [row("Parent", trace, "Reference", None)]
    details = []
    for arm in trial["arms"]:
        title = TITLES[arm["name"]]
        if arm.get("skip"):
            rows.append(row(title, {}, arm["skip"], None))
            continue
        shots = arm["starts"]
        reasons = sorted({r for s in shots for r in s["reasons"]})
        if not arm["agreement"]:
            reasons.append("start disagreement")
        selected = shots[arm["best"]] if arm["best"] is not None else {}
        if "trace" in selected:
            lines[title] = selected["trace"]
        rows.append(
            row(
                title,
                selected.get("trace", {}),
                "Pass" if arm["passed"] else ", ".join(reasons) or "No replay",
                selected.get("nmse"),
            )
        )
        details.append(
            {
                "edit": title,
                "equations": arm["spec"]["formula"]["equations"],
                "fitted": selected.get("shot", {}).get("parameters"),
                "starts": [
                    {
                        k: s.get(k)
                        for k in ("nmse", "off_unchanged", "reasons", "domain")
                    }
                    for s in shots
                ],
            }
        )
    what = (
        f"{pair['on']} minus {pair['off']} · {pair['driver']} · "
        f"observed {pair['target']} difference {pair['observed']:.5g} "
        f"at time {pair['peak_time']:g}"
    )
    if pair["changed_auxiliaries"]:
        what += (
            ". Other signals also changed ("
            + ", ".join(pair["changed_auxiliaries"])
            + "). This contrast cannot isolate causation."
        )
    return (
        f"<figure><figcaption>{escape(what)}</figcaption>"
        + _figure(trace, lines, pair["target"], path)
        + "</figure>"
        + table(
            [
                "Restricted fit",
                "At observed extreme",
                "RMSE through extreme",
                "Later RMSE",
                "Relative RMSE",
                "Training NMSE",
                "Restricted checks",
            ],
            rows,
        )
        + "<p>Relative RMSE divides error by the RMS observed difference. "
        f"A passing edit keeps all {len(trial['off'])} unexposed predictions "
        "identical to the sign-corrected control. "
        "The parent row shows the original fit.</p>"
        + _detail(
            "Sign corrections, equations, coefficients and start checks",
            {
                "corrected": trial["anchor_changes"],
                "parent agreement": trial["parent_agreement"],
                "alternatives": details,
            },
        )
    )


def _cost(rows: list) -> str:
    """Cost boundary if the warning forecasts alone change to abstentions."""
    warned = [r for r in rows if r["route"] == "warning"]
    if not warned or any(r["status"] != "forecast" for r in warned):
        return ""
    mean = fmean(r["nmse"] for r in warned)
    m = sum(bool(r.get("misses")) for r in warned)
    return (
        f"<p>On the {len(warned)} forecasts with warnings, mean NMSE was "
        f"{mean:.6f} and {m} events missed a peak or dip. "
        "If only these actions change, forecasting lowers empirical loss "
        f"when the cost of declining exceeds <b>{mean:.6f} + "
        f"({m}/{len(warned)}) λ</b>, "
        "where λ is an additional cost per affected event. "
        "Both costs are user choices in normalized loss units.</p>"
    )


def _section(root: Path, name: str, case: dict, lock: dict, evaluation: str) -> str:
    parts = [f"<h2>{escape(name)}</h2>"]
    records, folds, plots, extra = [], [], [], []
    for fold, item in case["folds"].items():
        label = f"{name}/{fold}"
        choice = sealed_read(root / label / "choice.json")
        outcome = sealed_read(root / "evaluation" / name / f"{fold}.json")
        if (
            choice["artifact_sha256"] != lock["choices"][label]
            or choice["plan"] != lock["plan"]
            or item["evaluation"] != outcome["artifact_sha256"]
            or outcome["study"] != evaluation
            or outcome["choice"] != choice["artifact_sha256"]
        ):
            raise ValueError("Unbound forecast record")
        records.extend(outcome["rows"])
        rows = [r for r in outcome["rows"] if r["status"] == "forecast"]
        reason = choice.get("reason") or ""
        check = choice.get("confirmation")
        if check:
            reason = (
                ", ".join(check["reasons"] + check["row"]["reasons"]) or "Confirmed"
            )
            extra.append(
                _detail(
                    f"{fold} · refitting {check['parent']} / {check['form']}",
                    check["row"]
                    | {
                        "admission checks": check["reasons"],
                        "domain": check.get("domain"),
                    },
                )
            )
        folds.append(
            [
                fold,
                ", ".join(item["omitted"]) or "All data fit",
                item["route"],
                item["review"] or "—",
                reason,
            ]
        )
        if rows:
            plots.append(
                f"<details><summary>{escape(fold)} · {len(rows)} forecasts</summary>"
                + _curves(rows, fold, "omitted-event forecasts")
                + "</details>"
            )
        for parent, trial in choice.get("trials", {}).items():
            heading = escape(f"{fold} · {parent} · training differences")
            if not all(
                s.replace("-", "").replace("_", "").isalnum()
                for s in (name, fold, parent)
            ):
                raise ValueError("Invalid figure label")
            block = _effects(trial, root / f"{name}-{fold}-{parent}.png")
            extra.append(
                f"<h3>{heading}</h3>" + block
                if fold == "full"
                else f"<details><summary>{heading}</summary>{block}</details>"
            )
        if fold == "full" and choice["model"]:
            model = choice["model"]
            extra.append(
                _detail(
                    "All-data model and independent review",
                    {
                        "equations": model["spec"]["formula"]["equations"],
                        "fit": model["fit"]["parameters"],
                        "review": outcome["review"],
                    },
                )
            )
    parts.extend(
        [
            table(["Fit", "Omitted events", "Decision", "Review", "Reason"], folds),
            _cost(records),
        ]
    )
    if plots:
        parts.append(
            "<details><summary>Event losses and missed extrema</summary>"
            + table(
                ["Event", "Route", "NMSE", "Misses"],
                [
                    [
                        r["event"],
                        r["route"],
                        number(r.get("nmse")),
                        len(r["misses"]) if "misses" in r else "—",
                    ]
                    for r in sorted(records, key=lambda r: r["event"])
                ],
            )
            + "</details>"
        )
    return "".join(parts + plots + extra)


def _resolution(root: Path, lock: dict) -> str:
    """Optional post-decision sensitivity analysis. No ranking or new fit."""
    d = root / "diagnostics" / "resolution-traces"
    if not (d / "summary.json").exists():
        return ""
    plan = sealed_read(d / "plan.json")
    review = sealed_read(d / "summary.json")
    if (
        plan["lock"] != lock["artifact_sha256"]
        or plan["artifact_sha256"] != review["plan"]
    ):
        raise ValueError("Mismatched replay audit")
    groups = {}
    for record, probe in review["results"].items():
        fold, phase = record.rsplit("/", 1)
        if fold not in lock["choices"]:
            raise ValueError("Unexpected fold")
        groups.setdefault(fold, {})[phase] = probe["grids"][-1]
    if not groups:
        return ""
    html = [
        "<h2>Why the unrestricted fits failed</h2>",
        "<p>After selection we held each rejected set of coefficients fixed "
        "and halved the integration step until the model passed a replay. "
        "The results below cannot change a forecast decision.</p>",
    ]
    for label, probes in groups.items():
        choice = sealed_read(root / label / "choice.json")
        confirmation = choice["confirmation"]
        trial = choice["trials"][confirmation["parent"]]
        arm = next(a for a in trial["arms"] if a["name"] == confirmation["form"])
        base = arm["starts"][arm["best"]]
        lines = {"Restricted": base["trace"]}
        rows = []
        for name, item in probes.items():
            if "trace" in item:
                lines[name] = item["trace"]
            rows.append(
                [
                    name,
                    item["steps"],
                    number(item.get("nmse")),
                    number(item.get("at_peak")),
                    number(item.get("relative_rmse")),
                    ", ".join(item.get("remaining", item["reasons"])),
                ]
            )
        html.append(f"<h3>{escape(label)}</h3>")
        html.append(
            _figure(
                base["trace"],
                lines,
                trial["pair"]["target"],
                root / (label.replace("/", "-") + "-replay.png"),
            )
        )
        html.append(
            table(
                [
                    "Attempt",
                    "Steps per interval",
                    "NMSE",
                    "At extreme",
                    "Relative RMSE",
                    "Remaining concerns",
                ],
                rows,
            )
        )
    return "".join(html)


def render(root: Path) -> Path:
    """Verify the binding of each scored fold to a prior decision."""
    data = sealed_read(root / "assessment.json")
    lock = sealed_read(root / "locked.json")
    score = sealed_read(root / "evaluation/plan.json")
    if (
        score["lock"] != lock["artifact_sha256"]
        or data["evaluation"] != score["artifact_sha256"]
        or lock["plan"] != sealed_read(root / "plan.json")["artifact_sha256"]
    ):
        raise ValueError("Wrong training panel")
    results = []
    sections = []
    for name, c in data["cases"].items():
        v = c["decision"]
        results.append(
            [
                name,
                f"{v['forecasted']}/{v['expected']}",
                v["warnings"],
                number(v["nmse"]),
                number(v["worst_nmse"]),
                c["excursion_misses"] if v["forecasted"] else "—",
                "Yes" if v["full"] else "No",
                "Pass" if v["passed"] else "Withheld",
            ]
        )
        sections.append(_section(root, name, c, lock, score["artifact_sha256"]))
    path = root / "REPORT.html"
    columns = [
        "Task",
        "Forecasts",
        "Warnings",
        "Mean NMSE",
        "Worst NMSE",
        "Events with misses",
        "Full fit",
        "Forecast rule",
    ]
    limit = sealed_read(root / "plan.json")["policy"]["limit"]
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forecast coverage and intervention response</title><style>{STYLE}</style><body>
<header>PHASE C &nbsp; / &nbsp; TRAINING DATA ONLY</header>
<h1>Forecast coverage and intervention response</h1>
<p>Each fold chooses a model before seeing any omitted outcomes.
A failed fit leaves its entire group without forecasts.
The all-data fit is checked separately. Validation and test data stayed closed.</p>
{table(columns, results)}
<p>Passing requires complete coverage, an all-data model and mean NMSE at
most {limit:g}. Each event and target has equal weight. A missing forecast
leaves the panel mean undefined. A recurring feature error alone allows a
warning. Independent pathway review is reported separately.</p>
<p>A training difference shows how a proposed revision fits the observed response.
Even if restricted fitting passes, the model must still survive a fit with all
supported coefficients free. These differences do not count as forecasts.</p>
{"".join(sections)}{_resolution(root, lock)}
<footer>Training decision digest · {lock["artifact_sha256"]}</footer>
</body></html>""")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(render(cli.parse_args().root))
