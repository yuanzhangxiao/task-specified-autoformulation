"""Compare sealed fixed-equation fits without loading a dataset or running a fitter."""

from __future__ import annotations

import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_meal_revision_policy import _table

MODELS = {
    "t2-fixed": "Fixed basal insulin",
    "t2-modulated": "Glucose-dependent basal insulin",
    "cstr-easy": "Concentration balance",
    "cstr-scalar": "Scalar temperature balance",
    "cstr-memory": "Two delayed contributions",
    "basin": "Transfer and outlet",
}
ARMS = {"constrained": "Constrained", "least_squares": "Least squares"}
UNITS = {
    "Gp": "Glucose (mg/kg)",
    "I": "Insulin (pmol/L)",
    "U": "Disposal\n(mg/kg/min)",
    "T": "Temperature (K)",
    "h_down": "Depth (m)",
}
TASKS = (
    ("T2-easy", ("t2-fixed", "t2-modulated"), ("Gp", "I", "U")),
    ("CSTR-easy", ("cstr-easy",), ("T",)),
    ("CSTR-hard", ("cstr-scalar", "cstr-memory"), ("T",)),
    ("Coupled basins", ("basin",), ("h_down",)),
)
EQUATIONS = {
    "T2-easy": """τₘ M' = meal - M                  M(0) = 0
τɢ Gₚ' = [Lɢ(M, Gₜ, EGP)]₊ - Gₚ
τᵢ I' = max(F, Lᵢ(Gₚ, EGP, meal, infusion)) - I
τₐ A' = z(I) - A                 A(0) = z(I(0))
U = Uii + [Lᵤ(Gₚ, Gₜ, A)]₊

Fixed     F = B
Modulated F = B exp(-k [(G* - Gₚ)/sɢ]₊)""",
    "CSTR-easy": """Z' = a (Tf - T) + b (Tj - T) + c (Cf - C)
T = Z - k C                       Z(0) = T(0) + k C(0)""",
    "CSTR-hard": """Scalar
T' = a + b Cf + c Tf + d (T - Tjf)

Two delayed contributions
T' = b - p ΔT + a₁ ΔCf + a₂ ΔTf + a₃ ΔTjf + z₁ + z₂
z₁' = -p₁ z₁ + g₁ ΔCf
z₂' = -p₂ z₂ + g₂ ΔTjf""",
    "Coupled basins": """Q = k₁ [h_up - crest_up]₊^1.5
D = k₂ [h_down - crest_down]₊^1.5
area_up h_up' = inflow_up - Q
area_down h_down' = inflow_down + Q - D""",
}
NOTES = {
    "T2-easy": (
        "The affine maps L use scaled signals. M stores meal history and A tracks "
        "standardized insulin z(I). B and G* are fasting levels estimated from "
        "training data. The positive part [x]₊ clips at zero. A fixed "
        "floor prevents a fall below min(B, I(0)). No validation schedule includes "
        "administered insulin. Clipping can leave the local direction check unresolved."
    ),
    "CSTR-easy": (
        "Concentration C and jacket temperature Tj are supplied. The change of "
        "variable avoids differentiating C. The reference comes from automatic "
        "term search with signal changes enabled."
    ),
    "CSTR-hard": (
        "Only Cf, Tf and Tjf drive temperature. Δ denotes a deviation from a "
        "training reference. The latent initial values are shared across runs. "
        "Both families can have low average error while failing the earlier "
        "pointwise temperature criterion. Reaction heat attribution remains open."
    ),
    "Coupled basins": (
        "The paired balances and both exponents were supplied. The upstream "
        "initial depth and geometry are public. The experiment estimates the "
        "hydraulic coefficients on noise-free development events."
    ),
}
STYLE = """
*{box-sizing:border-box}body{background:#edf3f3;color:#193348;margin:0;
font:16px/1.5 system-ui,sans-serif}main{background:white;padding:4%;margin:auto;
max-width:1200px}h1,h2,h3{line-height:1.18;letter-spacing:-.025em}
h1{font-size:clamp(28px,4vw,40px);margin:.35em 0}h2{margin:1.6em 0 .45em}
h3{margin:1.4em 0 .3em}p{max-width:95ch;margin:.6em 0}
nav,.mark{color:#00695e;font-size:.85rem;font-weight:650}
nav a{display:inline-block;margin:0 1em .4em 0;color:inherit}
section{border-top:1px solid #b8cfcc;margin-top:2em}
.scroll{overflow:auto;margin:1em 0}table{border-collapse:collapse;width:100%;
font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:.55em .7em;
text-align:right;border-bottom:1px solid #d3e1e0}th{background:#edf5f4}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
pre{white-space:pre-wrap;background:#f2f6f6;padding:1em;font:14px/1.6 monospace}
img{display:block;width:100%;min-width:760px}figure{margin:.5em 0 1em}
.caption,footer{font-size:14px;color:#4a6775}
@media print{img{min-width:0}figure,pre,table{break-inside:avoid}}
"""


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.5g}"


def _hit(row: dict) -> bool:
    return (
        row["status"] == "scored"
        and row["validation_nmse"] <= 1.1 * row["reference_nmse"]
    )


def _comparison(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        status = row["status"]
        if status == "scored":
            status = "Hit" if _hit(row) else "Above margin"
        lines.append(
            [
                MODELS[row["model"]],
                ARMS[row["arm"]],
                row["parameters"],
                row["evaluations"],
                _number(row["training_nmse"]),
                _number(row["validation_nmse"]),
                _number(row["reference_nmse"]),
                status,
            ]
        )
    return _table(
        [
            "Equation",
            "Fitter",
            "Parameters",
            "Evaluations",
            "Train NMSE",
            "Validation NMSE",
            "Reference NMSE",
            "Comparison",
        ],
        lines,
    )


def _insulin(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        f = row["features"]
        if row["status"] != "scored" or "peak_mae_minutes" not in f:
            continue
        lines.append(
            [
                MODELS[row["model"]],
                ARMS[row["arm"]],
                _number(f["suppression_gain"]),
                _number(f["peak_mae_minutes"]),
                f"{f['training_dips_captured']}/{f['training_dips_observed']}",
                f"{f['validation_dips_captured']}/{f['validation_dips_observed']}",
                f["local_direction_status"],
            ]
        )
    if not lines:
        return ""
    return _table(
        [
            "Equation",
            "Fitter",
            "Gain k",
            "Peak MAE (min)",
            "Training dips",
            "Validation dips",
            "Local direction",
        ],
        lines,
    ) + (
        "<p class='caption'>Peak timing error covers the three validation meals. "
        "Dip counts show captured events divided by observed events. "
        "The local check requires a constant leading sensitivity. The positive "
        "part in these equations can switch that response on and off.</p>"
    )


def _events(rows: list[dict], targets: tuple[str, ...]) -> dict:
    """Validate every plotted value and the shared public observation grid."""
    events = {}
    for row in rows:
        if row["status"] != "scored":
            continue
        series = {}
        for curve in row["curves"]:
            key = curve["trajectory_id"]
            if not key.startswith("val_") or key in series:
                raise ValueError("Expected distinct public validation events")
            t = np.asarray(curve["time"], dtype=float)
            if (
                t.ndim != 1
                or len(t) < 2
                or not np.isfinite(t).all()
                or not np.all(np.diff(t) > 0)
            ):
                raise ValueError("Invalid validation grid")
            for name in ("observed", "predicted"):
                values = curve[name]
                if set(values) != set(targets) or any(
                    np.shape(v) != t.shape or not np.isfinite(v).all()
                    for v in values.values()
                ):
                    raise ValueError("Invalid validation curves")
            series[key] = curve
        if not series:
            raise ValueError("Missing validation curves")
        if events:
            base = next(iter(events.values()))
            if set(series) != set(base) or any(
                curve[k] != base[event][k]
                for event, curve in series.items()
                for k in ("time", "observed")
            ):
                raise ValueError("Validation events or observations disagree")
        events[row["model"], row["arm"]] = series
    return events


def _plot(model: str, targets: tuple[str, ...], events: dict) -> str:
    """Draw every scored fit, with a second scale for small scalar residuals."""
    forecasts = {a: v for (m, a), v in events.items() if m == model}
    if not forecasts:
        return "<p>No scored forecasts for this equation.</p>"
    base = next(iter(forecasts.values()))
    n = max(2, len(targets))
    fig = Figure(figsize=(11.5, 2 * n + 0.55), layout="constrained")
    axes = fig.subplots(n, len(base), sharex="col", sharey="row", squeeze=False)
    styles = {"constrained": ("#007e78", "-"), "least_squares": ("#c05a19", "--")}
    legend = {}
    for i, key in enumerate(sorted(base)):
        t = base[key]["time"]
        for j in range(n):
            ax = axes[j, i]
            residual = j >= len(targets)
            target = targets[0] if residual else targets[j]
            y = np.asarray(base[key]["observed"][target])
            if residual:
                ax.axhline(0, lw=0.8, color="#30495b")
            else:
                (legend["Observed"],) = ax.plot(t, y, lw=3.2, color="#192f43")
            for arm, data in forecasts.items():
                pred = np.asarray(data[key]["predicted"][target])
                color, style = styles[arm]
                (legend[ARMS[arm]],) = ax.plot(
                    t, pred - y if residual else pred, lw=1.7, color=color, ls=style
                )
            if not i:
                ax.set_ylabel("Forecast - observed" if residual else UNITS[target])
            if not j:
                ax.set_title(key, loc="left", size=10, color="#305468")
            if j == n - 1:
                ax.set_xlabel("Time" if target == "T" else "Time (min)", size=9)
            ax.set_xlim(t[0], t[-1])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(length=0, labelsize=8, pad=4)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#c0d5d6")
            ax.grid(axis="y", color="#dde9e9", lw=0.75)
    fig.legend(
        legend.values(),
        legend.keys(),
        loc="outside upper center",
        frameon=False,
        ncols=len(legend),
    )
    out = BytesIO()
    fig.savefig(out, format="png", dpi=145)
    encoded = b64encode(out.getvalue()).decode("ascii")
    return (
        f'<figure class="scroll"><img alt="{MODELS[model]} validation trajectories" '
        f'src="data:image/png;base64,{encoded}"></figure>'
    )


def _loss_report(root: Path, summary: dict) -> str:
    """Verify the parent and training choices before displaying diagnostics."""
    folder = root / "objectives"
    if not (folder / "summary.json").exists():
        return ""
    control = sealed_read(folder / "summary.json")
    lock = sealed_read(folder / "frozen.json")
    if (
        control["parent"] != summary["frozen"]
        or control["frozen"] != lock["artifact_sha256"]
    ):
        raise ValueError("Different fitting comparison")
    records = {
        k: sealed_read(folder / f"{k}.json")
        for k in ("pooled", "event", "flat_only", "varying_only", "minima")
    }
    if any(lock[k] != v["artifact_sha256"] for k, v in records.items()):
        raise ValueError("Changed diagnostic training records")
    scores = control["scores"]
    temperatures = _table(
        [
            "Temperature scaling",
            "Evaluations",
            "Train NMSE",
            "Validation NMSE",
            "Validation RMSE (K)",
            "Flat run RMSE (K)",
        ],
        [
            [
                name,
                records[k]["fit"]["evaluations"],
                _number(records[k]["training"]["nmse"]),
                _number(scores[k]["nmse"]),
                _number(scores[k]["rmse"]["T"]),
                _number(records[k]["training"]["event_mse"]["train_000"]["T"] ** 0.5),
            ]
            for k, name in (
                ("pooled", "One SD across all runs"),
                ("event", "One SD per run"),
                ("flat_only", "Individual SD only for the flat run"),
                ("varying_only", "Individual SD only for varying runs"),
            )
        ],
    )
    trials = records["minima"]["trials"]
    insulin = _table(
        [
            "Gain k",
            "Train NMSE",
            "Error at minimum (pmol/L)",
            "Dips captured",
            "False dips",
        ],
        [
            [
                t["gain"],
                _number(t["metrics"]["nmse"]),
                _number(t["metrics"]["observed_nadir_mae"]),
                f"{t['metrics']['train_dips_captured']}/"
                f"{t['metrics']['train_dips_observed']}",
                t["metrics"]["train_false_dips"],
            ]
            for t in trials
        ],
    )
    outcomes = []
    for name, policy in [
        ("Whole trajectory", "nmse"),
        ("Error at minimum", "observed_nadir_mae"),
    ]:
        outcome = scores[policy]
        if outcome["gain"] != records["minima"]["chosen"][policy]:
            raise ValueError("Validation gain differs from the training choice")
        outcomes.append(
            [
                name,
                outcome["gain"],
                _number(outcome["nmse"]),
                _number(outcome["observed_nadir_mae"]),
                f"{outcome['val_dips_captured']}/{outcome['val_dips_observed']}",
                outcome["val_false_dips"],
            ]
        )
    outcome_table = _table(
        [
            "Training objective",
            "Gain k",
            "Validation NMSE",
            "Error at minimum (pmol/L)",
            "Dips captured",
            "False dips",
        ],
        outcomes,
    )
    return (
        '<section id="loss"><h2>What does the training objective change?</h2>'
        "<p>These follow-ups reused public validation after the primary experiment. "
        "Each choice was fixed on training data before scoring it. "
        "They do not contribute to the counts above.</p>"
        "<h3>CSTR-hard · Same four coefficients, different weights</h3>"
        "<p>Both runs used the same scalar equation, initial guesses, least-squares "
        "solver and evaluation limit. Scaling by each event's standard deviation "
        "weights quieter runs more. Reporting uses a common scale.</p>"
        + temperatures
        + "<p>All 16 training runs entered every fit. The flat run has nearly zero "
        "variation, so scaling it separately divides residuals by the numerical "
        "floor of one millionth of the pooled SD. Its weight per squared error "
        "then exceeds that of any other run by more than ten billion times. The "
        "last two rows isolate that effect. In each case the remaining runs use "
        "the pooled SD. The flat-only fit exhausted the evaluation budget.</p>"
        + "<h3>T2-easy · A coefficient that changes insulin recovery</h3>"
        "<p>The fixed-floor least-squares fit supplied every coefficient except "
        "the suppression gain. We tried six gains from the earlier study and "
        "compared predictions at the time of the lowest recorded insulin after "
        "the initial sample of each training run. This uses all 16 training runs.</p>"
        + insulin
        + "<p>The two choices below were then scored on all four validation schedules. "
        "A dip requires a drop of more than 1 pmol/L below the smaller of the "
        "resting level and initial insulin. Capturing a dip somewhere in an event "
        "does not establish its timing.</p>" + outcome_table + "</section>"
    )


def render(root: Path) -> Path:
    """Build a standalone review from one immutable public validation summary."""
    summary = sealed_read(root / "summary.json")
    if summary.get("test_data_opened", False) is not False:
        raise ValueError("Only public development evidence can be displayed")
    records = summary["rows"]
    by_id = {(r["model"], r["arm"]): r for r in records}
    expected = [(m, a) for m in MODELS for a in ARMS]
    if len(records) != len(expected) or set(by_id) != set(expected):
        raise ValueError("Expected exactly one record per model and fitter")
    rows = [by_id[k] for k in expected]
    nav = "".join(
        f'<a href="#task{i}">{task}</a>' for i, (task, _, _) in enumerate(TASKS)
    )
    detail = _loss_report(root, summary)
    if detail:
        nav += '<a href="#loss">Training objectives</a>'
    hits = sum(_hit(r) for r in rows)
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>Reference equation refits</title><style>{STYLE}</style><main>",
        '<div class="mark">PHASE C &nbsp; / &nbsp; PUBLIC VALIDATION</div>',
        "<h1>Can the fitters recover the reference forecasts?</h1>",
        f"<p><strong>{hits} of {len(rows)} fits</strong> reached or beat "
        "their reference accuracy within a 10% relative NMSE margin. "
        "This diagnostic measures forecast accuracy from supplied equations. "
        "It does not certify the mechanism or demonstrate automatic discovery.</p>",
        "<p>"
        + " · ".join(
            f"{label} <b>{sum(_hit(r) for r in rows if r['arm'] == arm)}"
            f" of {len(MODELS)}</b>"
            for arm, label in ARMS.items()
        )
        + "</p>",
        "<p>The CSTR-easy comparison uses the historical automatic search "
        "as its reference. The earlier assisted balance reached 2.012e-8.</p>",
        f"<nav>{nav}</nav>",
        _comparison(rows),
        "<p>Both fitters get two starts and at most 1,000 evaluations per equation. "
        "Constrained fitting enforces nonnegativity on sampled training targets "
        "with SLSQP. Least squares checks it after fitting. No saved coefficients "
        "are supplied. Training includes the initial sample in the objective. "
        "Constrained fitting charges fine-grid checks inside its limit. Least "
        "squares checks the grid after optimization. The budgets do not imply "
        "identical computing time.</p>",
        "<p>Reported NMSE excludes initial samples. Each target's mean squared "
        "error is divided by the training variance. Targets and events have equal "
        "weight. A hit requires validation NMSE at most 1.10 times the reference. "
        "Both fits remain visible regardless of score. Overlapping curves are "
        "easiest to compare using the residuals below each scalar forecast.</p>",
    ]
    if detail:
        parts.append(detail)
    for i, (task, models, targets) in enumerate(TASKS):
        group = [r for r in rows if r["model"] in models]
        events = _events(group, targets)
        parts.extend(
            [
                f'<section id="task{i}"><h2>{task}</h2>',
                f"<pre>{escape(EQUATIONS[task])}</pre><p>{NOTES[task]}</p>",
            ]
        )
        if task == "T2-easy":
            parts.append(_insulin(group))
        for model in models:
            pair = [r for r in group if r["model"] == model]
            if pair[0]["reference_nmse"] != pair[1]["reference_nmse"]:
                raise ValueError("Model references disagree across fitters")
            ref = _number(pair[0]["reference_nmse"])
            parts.append(f"<h3>{MODELS[model]}</h3><p>Reference NMSE <b>{ref}</b></p>")
            for r in pair:
                if r["status"] == "scored":
                    rmse = r["features"]["rmse"]
                    values = " · ".join(f"{t} {_number(rmse[t])}" for t in targets)
                    parts.append(
                        f'<p class="caption">{ARMS[r["arm"]]} RMSE {values}</p>'
                    )
            parts.append(_plot(model, targets, events))
        parts.append("</section>")
    parts.append(
        f"<footer>Summary digest <code>{summary['artifact_sha256']}</code></footer>"
    )
    path = root / "REPORT.html"
    path.write_text("".join(parts) + "</main></html>", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
