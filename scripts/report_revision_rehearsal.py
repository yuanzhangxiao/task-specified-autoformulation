"""Render sealed training decisions, equations and intervention differences offline."""

from __future__ import annotations

import argparse
import base64
import json
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_revision_rehearsal as study


def table(head, rows) -> str:
    """Escape all free text, including equation and channel names."""

    def cells(tag, items):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in items)
            + "</tr>"
        )

    return (
        "<div><table><thead>"
        + cells("th", head)
        + "</thead><tbody>"
        + "".join(cells("td", row) for row in rows)
        + "</tbody></table></div>"
    )


def number(x):
    return "—" if x is None else f"{x:.5g}"


def unique_checks(entry: dict) -> list[dict]:
    """Count one observation once even if it rules out two readings."""
    return list(
        {
            (w["driver"], w["target"], tuple(w["events"]), w["time"]): w
            for w in entry["contrasts"]
        }.values()
    )


def _detail(label, record):
    return (
        f"<details><summary>{escape(label)}</summary><pre>"
        + escape(json.dumps(record, indent=2, ensure_ascii=False))
        + "</pre></details>"
    )


def _figure(driver, witness, series):
    """Show actual B minus A on the same scale as all available fitted contrasts."""
    target = witness["target"]
    first, second = witness["events"]
    fig = Figure(figsize=(9.4, 3.1), constrained_layout=True)
    ax = fig.subplots()
    ax.axhline(0, color="#cdced2", linewidth=0.8)
    ax.axvline(witness["time"], color="#7d838b", linewidth=1, linestyle=":")
    styles = [("#11796f", "-"), ("#c14b30", "--"), ("#54469b", "-."), ("#b67a13", ":")]
    values = []
    for i, (label, curves) in enumerate(series.items()):
        a, b = curves[first], curves[second]
        if a["time"] != b["time"]:
            raise ValueError("Different time grids")

        def delta(field, a=a, b=b):
            return np.subtract(b[field][target], a[field][target])

        if i == 0:
            ax.plot(
                a["time"], delta("observed"), color="#19253a", lw=3, label="Observed"
            )
        values.append(number(delta("predicted")[a["time"].index(witness["time"])]))
        color, line = styles[i % len(styles)]
        ax.plot(
            a["time"], delta("predicted"), color=color, lw=1.8, ls=line, label=label
        )
    ax.set(xlabel="Time on the supplied grid", ylabel=f"Difference in {target}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.01), ncol=len(series) + 1, frameon=False
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    img = base64.b64encode(buf.getvalue()).decode()
    caption = (
        f"{driver} · {second} - {first} · {target} difference "
        f"at {witness['time']:g} = {number(witness['difference'])}"
    )
    if witness["other_changes"]:
        caption += " · Also changed " + ", ".join(witness["other_changes"])
    return (
        f"<figure><figcaption>{escape(caption)}</figcaption>"
        + table(["Observed", *series], [[number(witness["difference"]), *values]])
        + f'<img alt="{escape(caption)}" src="data:image/png;base64,{img}"></figure>'
    )


def _membership(case, key):
    return " + ".join(a for a, r in case["arms"].items() if key in r["tested"])


def describe(case, review, fits):
    """Separate argument for a requirement from the fitted model's behavior."""
    if not case["arms"]:
        return _detail("Reasons for abstention", case["reasons"])
    rows, series, details, checks = [], {}, [], []
    flags = []
    for i, (key, model) in enumerate(case["models"].items(), 1):
        label = f"M{i}"
        audit = review.get(key, {})
        if model["tentative_edit"]:
            edit = model["tentative_edit"]
            label += f" ({edit['driver']} → {edit['target']})"
        problems = fits[key].get("audit", {}).get("reasons", [])
        if problems:
            flags.append(f"<li>{escape(label + ' · ' + ', '.join(problems))}</li>")
        tests = unique_checks(model)
        ok = sum(w["same_direction"] and w["within_contrast_tolerance"] for w in tests)
        rows.append(
            (
                label,
                _membership(case, key),
                model["family"],
                number(model["ordinary_nmse"]),
                number(model["nmse"]),
                model["fit_status"],
                f"{ok}/{len(tests)}" if tests else "—",
                audit.get("status", "—"),
                "Conditional" if model["qualified"] else ", ".join(model["reasons"]),
            )
        )
        for w in tests:
            checks.append(
                (
                    label,
                    w["driver"],
                    w["target"],
                    " → ".join(w["events"]),
                    number(w["time"]),
                    number(w["observed"]),
                    number(w["predicted"]),
                    number(abs(w["observed"] - w["predicted"])),
                    number(2 * w["tolerance"]),
                )
            )
        if audit and fits[key]["curves"]:
            series[label.split()[0]] = {
                r["trajectory_id"]: r for r in fits[key]["curves"]
            }
        details.append(
            _detail(
                label + " · Equations, coefficients, reasons and audit",
                {
                    "formula": (model["model"] or {}).get("formula"),
                    "role": (model["model"] or {})
                    .get("graph", {})
                    .get("variable_types"),
                    "reviewed_fit": key,
                    "decisions": {k: v for k, v in model.items() if k != "model"},
                    "independent_review": audit,
                },
            )
        )
    lead = table(
        [
            "Input",
            "Interpretation",
            "Evidence",
            "Required responses",
            "Pairs with other signals fixed",
        ],
        [
            (
                u,
                case["obligations"][u]["judgement"],
                case["obligations"][u]["confidence"],
                ", ".join(y for x, y in case["required_effects"] if x == u) or "Open",
                ev["isolated_pairs"],
            )
            for u, ev in case["evidence"].items()
        ],
    )
    outcomes = table(
        [
            "Fit",
            "Arm",
            "Family",
            "Initial NMSE",
            "Final NMSE",
            "Fitter",
            "Matched",
            "Review",
            "Decision",
        ],
        rows,
    )
    figures = []
    if series:
        for driver, ev in case["evidence"].items():
            choices = ev["contrasts"].get("independent", {})
            if choices:
                strongest = max(
                    choices.values(),
                    key=lambda w: abs(w["difference"]) / w["tolerance"],
                )
                figures.append(_figure(driver, strongest, series))
    replay = ""
    if checks:
        replay = (
            "<details><summary>Measured differences and allowed errors</summary>"
            + table(
                [
                    "Fit",
                    "Driver",
                    "Target",
                    "Pair",
                    "Time",
                    "Observed",
                    "Fitted",
                    "Abs. error",
                    "Limit",
                ],
                checks,
            )
            + "</details>"
        )
    return (
        lead
        + outcomes
        + ("<ul>" + "".join(flags) + "</ul>" if flags else "")
        + "".join(figures)
        + replay
        + _detail(
            "Added requirements and assumptions",
            {
                k: case[k]
                for k in ("added_paths", "assumptions", "open_inputs", "obligations")
            },
        )
        + "".join(details)
    )


def _counts(case, arm):
    record = case["arms"].get(arm)
    if not record:
        return "—"
    return f"{len(record['retained'])}/{len(record['tested'])}"


def coverage(checks: list[dict], multiplier: int) -> str:
    """Freeze each recorded measurement and vary only the replay tolerance."""
    if not checks:
        return "—"
    count = sum(
        w["same_direction"] and w["error_bound"] <= multiplier * w["tolerance"]
        for w in checks
    )
    return f"{count}/{len(checks)}"


def _sensitivity_table(cases):
    """Explain the differences between a numerical pass and a recommendation."""
    rows = []
    for name, case in cases.items():
        for i, (k, fit) in enumerate(case["models"].items(), 1):
            if fit["fit_status"] == "retain":
                tests = unique_checks(fit)
                rows.append(
                    (
                        name,
                        f"M{i}",
                        _membership(case, k),
                        number(fit["nmse"]),
                        *(coverage(tests, m) for m in (1, 10, 50)),
                    )
                )
    return (
        "<h2>How strict is the difference check?</h2>"
        "<p>Only models retained by the fitter are shown. The columns count "
        "the same measured differences reproduced as the allowance per "
        "observation varies from 1% to 50% of the training standard deviation. "
        "Every match still needs the right direction. Only 1% was used for "
        "selection. This sensitivity analysis changes no decisions.</p>"
        + table(["Task", "Fit", "Arm", "NMSE", "1%", "10%", "50%"], rows)
    )


def _integrated_table(root):
    """Keep a separately fitted cohort distinct from the matched study."""
    path = root / "integrated.json"
    if not path.exists():
        return ""
    results = sealed_read(path)["cases"]
    rows, details = [], []
    for name, result in results.items():
        rows.append(
            (
                name,
                result.get("screen", "—"),
                result["forecast"],
                number(result["training_nmse"]),
                ", ".join(result.get("unconfirmed_inputs", [])) or "—",
            )
        )
        details.append(_detail(name + " · Decision, routes and assumptions", result))
    return (
        "<h2>Separate check on Orion's training decisions</h2>"
        "<p>These are separate runs with a different budget and retry policy. "
        "They use the difference check as a diagnostic. A selected forecast "
        "is a hypothesis conditional on the listed assumptions. A clear "
        "screen only means the checked clauses had no detected conflict.</p>"
        + table(
            ["Run", "Evidence", "Forecast", "Training NMSE", "Unconfirmed inputs"], rows
        )
        + "".join(details)
    )


def _control_table(root):
    path = root / "uncertainty/controls.json"
    if not path.exists():
        return ""
    cases = sealed_read(path)["cases"]
    return (
        "<h2>What an unresolved requirement means</h2>"
        "<p>One synthetic system, identical target trajectories. The "
        "second signal changes across runs only in the drift conditions. "
        "An omitted input is optional. A declared input stays mandatory "
        "even if other signals could explain its effect.</p>"
        + table(
            ["Input", "Comparison", "Conclusion", "New path", "Conditional models"],
            [
                (
                    label.split("-")[0],
                    label.split("-")[1],
                    case["obligations"]["drive"]["judgement"],
                    ", ".join(
                        p["source"] + " → " + p["target"] for p in case["added_paths"]
                    )
                    or "None",
                    _counts(case, "revised"),
                )
                for label, case in cases.items()
            ],
        )
        + "<p>With a second signal changing, a good fit cannot establish "
        "which input caused the response. "
        "An unresolved reading stays open even if no fitted model represents it.</p>"
    )


STYLE = """body{font:16px/1.55 system-ui;
color:#19253a;background:#fafaf8;margin:3% auto;
max-width:1170px;padding:0 3%}header{font-weight:700;color:#11796f;letter-spacing:.13em}
h1,h2{line-height:1.15} h2{margin-top:2em}p{max-width:86ch}div{overflow:auto}
table{border-collapse:collapse;font-size:14px;margin:.6em 0 1em;width:100%}
td,th{text-align:left;
padding:.6em;border-bottom:1px solid #d9dce3;overflow-wrap:anywhere}
th{background:#e6efeb}details{padding:.55em;border-bottom:1px solid #d9dce3}
summary{cursor:pointer;color:#22585c}pre{white-space:pre-wrap;overflow-wrap:anywhere}
figure{margin:1em auto;
background:white;padding:1em}figcaption{font-weight:600;font-size:.93em}
img{width:100%}"""


def render(root: Path) -> Path:
    """Read only locked fits. The release audit cannot alter the ordering."""
    selected = sealed_read(root / "selection.json")
    review = sealed_read(root / "review.json")
    if (
        review["selection"] != selected["artifact_sha256"]
        or selected["source"] != sealed_read(root / "completed.json")["artifact_sha256"]
    ):
        raise ValueError("Mismatched report inputs")
    cases = selected["cases"]
    report = [
        "<!doctype html><html lang=en><meta charset=utf-8><meta "
        "name=viewport content='width=device-width, initial-scale=1'>",
        "<title>Specification revision and fitting recovery</title><style>",
        STYLE,
        "</style><body><header>PHASE C &nbsp; / &nbsp; TRAINING ONLY</header>",
        "<h1>Which hypotheses survived fitting?</h1>",
        "<p>The original constructor and the revised constructor each get "
        "two slots. Identical fits are shared. Both face the same final "
        "checks. "
        "An abstention says that none of the tested candidates qualified "
        "in budget. It leaves the scientific question open.</p>",
        table(
            [
                "Task",
                "Original",
                "Revised",
                "Open inputs",
                "Delay slot",
                "Revised decision",
            ],
            [
                (
                    name,
                    _counts(c, "original"),
                    _counts(c, "revised"),
                    ", ".join(c.get("open_inputs", [])) or "—",
                    c.get("reservation", {}).get("status", "—"),
                    c["status"],
                )
                for name, c in cases.items()
            ],
        ),
        _control_table(root),
        _sensitivity_table(cases),
        _integrated_table(root),
        "<h2>Reading the comparisons</h2><p>Each curve subtracts two "
        "training runs, using the strongest recorded difference per driver "
        "relative to the target scale. The vertical line locates the "
        "measurement. Other signals changing alongside a driver prevent "
        "attribution.</p>",
        "<p>Matched counts unique recorded differences with the correct "
        "sign and error at most 2% of the target's pooled training "
        "standard deviation. A dash means no decisive comparison. Initial "
        "NMSE follows the ordinary fit. Final NMSE includes recovery when "
        "requested. Review checks the original public mechanisms after "
        "selection.</p>",
        "<p>These thresholds are strict. Failing to reproduce the size "
        "of a change leaves the hypothesis open. The strongest observed "
        "differences below include comparisons with other signals changing. "
        "Only isolated differences count toward the matched totals.</p>",
    ]
    for name, _, _, fits in study.read(root):
        report.extend(
            [
                f"<h2>{escape(name)}</h2>",
                describe(cases[name], review["audit"].get(name, {}), fits),
            ]
        )
    report.append(
        '<p><a href="selection.json">Decisions and model parameters</a> · '
        '<a href="review.json">Independent review</a></p></body></html>'
    )
    path = root / "REPORT.html"
    path.write_text("".join(report))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    print(render(parser.parse_args().root))
