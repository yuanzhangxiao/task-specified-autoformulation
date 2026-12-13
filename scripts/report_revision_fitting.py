"""Render matched-response diagnostics from the sealed training experiment only."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from html import escape
from math import isfinite
from pathlib import Path
from statistics import median

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_automatic_construction import STYLE
from scripts.report_t2_meal_revision_policy import _table

ROOT = Path("output/orion-revision-fitting-20261212")
ARMS = {
    "start": ("Calibrated start", "#8954b0", "6 3"),
    "pooled": ("Pooled", "#bd4d10", ""),
    "constrained": ("Constrained", "#2875b6", "10 3 2 3"),
    "protected": ("Protected", "#00816e", ""),
    "observed": ("Observed", "#16263c", "3 4"),
}
FORMS = {"both": "Combined", "direct": "Direct", "filtered": "Filtered"}
STYLE += """
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(406px,100%),1fr));
gap:12px}.plots svg{display:block;width:100%;background:white;font-size:12px}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;font-weight:600}
.legend span{display:flex;gap:5px;align-items:center}
"""


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.5g}"


def _line(name: str, points: str) -> str:
    _, color, dash = ARMS[name]
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline points="{points}" fill="none" stroke="{color}"'
        f' stroke-width="2.1"{pattern}/>'
    )


def _chart(title: str, times: list[float], curves: dict, mark: float) -> str:
    """Use shared times and a separate labelled ordinate for each quantity."""
    if not curves:
        return ""
    if len(times) < 2 or not all(
        isfinite(t) and t > prev
        for t, prev in zip(times, [-float("inf"), *times[:-1]], strict=True)
    ):
        raise ValueError("Invalid time grid")
    values = [v for ys in curves.values() for v in ys]
    if not all(isfinite(v) for v in values):
        raise ValueError("Invalid curve")
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad

    def x(t):
        return 66 + 365 * (t - times[0]) / (times[-1] - times[0])

    def y(v):
        return 188 - 144 * (v - lo) / (hi - lo)

    svg = [
        f'<svg viewBox="0 0 450 224" role="img" aria-label="{escape(title)}">',
        f'<text x="16" y="23" font-weight="600">{escape(title)}</text>',
        f'<path d="M{x(mark):.2f} 44v144" stroke="#9facb3" stroke-dasharray="4 4"/>',
    ]
    for k in range(5):
        t, v = times[0] + (times[-1] - times[0]) * k / 4, lo + (hi - lo) * k / 4
        svg.extend(
            [
                f'<path d="M66 {y(v)}h365" stroke="#dae3e7"/>',
                f'<text x="60" y="{y(v) + 4}" text-anchor="end">{v:.4g}</text>',
                f'<text x="{x(t)}" y="209" text-anchor="middle">{t:g}</text>',
            ]
        )
    for name in ARMS:
        if name in curves:
            xy = " ".join(
                f"{x(t):.1f},{y(v):.1f}"
                for t, v in zip(times, curves[name], strict=True)
            )
            svg.append(_line(name, xy))
    return "".join(svg) + "</svg>"


def _plots(rows: dict, unit: str) -> str:
    """Compare real events and the model's isolated input change separately."""
    first = next(iter(rows.values()))
    base = first["series"]
    signals = defaultdict(dict)
    for arm, pair in rows.items():
        data = pair["series"]
        if (
            any(not pair[k].startswith("train_") for k in ("on", "off"))
            or any(data[k] != base[k] for k in ("time", "observed_on", "observed_off"))
            or pair["peak_time"] != first["peak_time"]
            or pair["peak_time"] not in data["time"]
        ):
            raise ValueError("Mismatched events across fits")
        signals["on"][arm] = data["predicted_on"]
        signals["off"][arm] = data["predicted_off"]
        if data["conditional"] is not None:
            signals["isolated"][arm] = data["conditional"]
    for key in ("on", "off"):
        signals[key]["observed"] = base["observed_" + key]
    for arm, curve in signals["on"].items():
        signals["difference"][arm] = [
            y - x for x, y in zip(signals["off"][arm], curve, strict=True)
        ]
    legend = "".join(
        f'<span><svg width="30" height="6">{_line(a, "0,3 30,3")}</svg>'
        f"{ARMS[a][0]}</span>"
        for a in signals["on"]
    )
    charts = [
        ("difference", "Difference between events"),
        ("isolated", "Model response to input alone"),
        ("on", first["on"]),
        ("off", first["off"]),
    ]
    plots = "".join(
        _chart(f"{title} · {unit}", base["time"], signals[k], first["peak_time"])
        for k, title in charts
    )
    return f'<div class="legend">{legend}</div><div class="plots">{plots}</div>'


def _arms(case: dict) -> list[str]:
    return [k for k in ARMS if k in case["arms"]]


def _group(rows: list[dict], name: str) -> list:
    """Keep all requests in counts and explicitly scope the scored subset."""
    arms = [(c["arms"][name], c["scores"].get(name) or {}) for c in rows]
    paired = [a for a, _ in arms if a["passed"]]
    omitted = [
        score["nmse"]
        for a, score in arms
        if a["passed"] and score.get("nmse") is not None and not score["reasons"]
    ]
    return [
        FORMS[rows[0]["form"]],
        ARMS[name][0],
        len(arms),
        sum(a["eligible"] for a, _ in arms),
        len(paired),
        sum(a["reliable"] for a in paired) if name != "start" else "—",
        len(omitted),
        _num(median(omitted)) if omitted else "—",
    ]


def _case(case: dict, entries: list[dict], expand: bool) -> str:
    """Include failed qualifications and every matched pair, including controls."""
    unit = "pmol/L" if case["task"] == "t2-easy" else "K"
    names = _arms(case)
    choice = case["selected"]
    chosen = ARMS[choice][0] if choice else "No selection"
    label = f"{case['parent_id']} · {FORMS[case['form']]} · {chosen}"
    parent = case["scores"].get("parent") or {}
    table = []
    details = []
    by_pair = defaultdict(dict)
    for name in names:
        a = case["arms"][name]
        m = a["metrics"] or {}
        score = case["scores"].get(name) or {}
        ref = m.get("reference") or {}
        stops = a["attempts"]
        matches = sum(s["terminal_matches"] for s in stops)
        result = (
            "Pass"
            if a["passed"]
            else "Contrast missed"
            if a["eligible"]
            else "Excluded"
        )
        table.append(
            [
                ARMS[name][0],
                result,
                _num(m.get("nmse")),
                _num(score.get("nmse")) if not score.get("reasons") else "Excluded",
                _num(m.get("minima", {}).get("U-Uii")),
                "Yes" if m.get("effective") else "No" if m else "—",
                "Yes" if a["reliable"] else "No" if stops else "—",
                f"{matches}/{len(stops)}" if stops else "—",
                a["calls"],
            ]
        )
        detail = {
            "fit": {k: v for k, v in m.items() if k != "pairs"},
            "fit exclusions": a["reasons"],
            "omitted": {k: v for k, v in score.items() if k != "curves"},
            "stops": stops,
        }
        details.append(
            f"<b>{ARMS[name][0]}</b><pre>{escape(json.dumps(detail, indent=2))}</pre>"
        )
        for p in m.get("pairs") or [{}]:
            if p:
                by_pair[p["on"], p["off"]][name] = p
            entries.append(
                {
                    "panel": case["panel"],
                    "parent": case["parent_id"],
                    "start": case["start"],
                    "form": case["form"],
                    "arm": name,
                    "selected": name == choice,
                    "eligible": a["eligible"],
                    "passed": a["passed"],
                    "reliable": a["reliable"] if stops else None,
                    "calls": a["calls"],
                    "matches": matches if stops else None,
                    "terminal_conditions": json.dumps(stops),
                    "fit_nmse": m.get("nmse"),
                    "omitted_nmse": score.get("nmse"),
                    "omitted_reasons": json.dumps(score.get("reasons")),
                    "parent_omitted_nmse": parent.get("nmse"),
                    "parent_omitted_reasons": json.dumps(parent.get("reasons")),
                    "fit_reasons": json.dumps(a["reasons"]),
                    "effective": m.get("effective"),
                    "resolved": m.get("resolved"),
                    "min_U_minus_Uii": m.get("minima", {}).get("U-Uii"),
                    "parent_drift_sd": ref.get("max_departure_sd"),
                    "event_regressions": json.dumps(ref.get("event_regressions")),
                    **{
                        k: p.get(k)
                        for k in (
                            "on",
                            "off",
                            "onset",
                            "peak_time",
                            "observed",
                            "predicted",
                            "rmse",
                            "rms",
                            "conditional",
                            "conditional_max_abs",
                            "adequate",
                        )
                    },
                    "peaks": json.dumps(p.get("absolute_peaks")),
                }
            )
    result = _table(
        [
            "Fit",
            "Decision",
            "Fit NMSE",
            "Omitted NMSE",
            "Min U - Uii",
            "Path",
            "Reliable",
            "Stops match",
            "Calls",
        ],
        table,
    )
    if parent:
        parent_score = "Excluded" if parent["reasons"] else _num(parent["nmse"])
        result += f'<p class="caption">Parent omitted NMSE · {parent_score}</p>'
    for (on, off), rows in sorted(by_pair.items()):
        initial = next(iter(rows.values()))
        result += (
            f"<h3>{escape(on)} - {escape(off)}</h3>"
            f"<p>Contrast begins at {initial['onset']:g}. The observed difference "
            f"has its largest magnitude at {initial['peak_time']:g} "
            f"({initial['observed']:+.4g} {unit}).</p>"
        )
        result += _plots(rows, unit)
        result += _table(
            [
                "Fit",
                "Δ at peak",
                "Input alone",
                "Paired RMSE",
                "Absolute peak time",
                "Observed peak time",
                "Pair",
            ],
            [
                [
                    ARMS[n][0],
                    _num(p["predicted"]),
                    _num(p["conditional"]),
                    _num(p["rmse"]),
                    _num(p["absolute_peaks"][on]["predicted_time"]),
                    _num(p["absolute_peaks"][on]["observed_time"]),
                    "Pass" if p["adequate"] else "Miss",
                ]
                for n, p in rows.items()
            ],
        )
    opened = " open" if expand else ""
    return (
        f"<details{opened}><summary>{escape(label)}</summary>{result}"
        "<details><summary>Event errors, solver stops and physical checks</summary>"
        + "".join(details)
        + "</details></details>"
    )


def _overview(cases: list[dict]) -> str:
    """Keep warm results distinct from the corresponding ordinary starts."""
    by_form = defaultdict(list)
    for c in cases:
        by_form[c["form"]].append(c)
    return _table(
        [
            "Form",
            "Fit",
            "Attempts",
            "Eligible",
            "Pass",
            "Also reliable",
            "Scorable passes",
            "Median omitted NMSE",
        ],
        [
            _group(by_form[f], name)
            for f in FORMS
            if f in by_form
            for name in _arms(by_form[f][0])
        ],
    )


def _warm(cases: list[dict]) -> str:
    """Display the complete seven-model comparison, without survivor filtering."""

    def response(a):
        m = a.get("metrics")
        if not m or not m.get("pairs"):
            return "—"
        p = m["pairs"][0]
        mark = "" if a["passed"] else " *"
        return f"{p['predicted']:+.3f} / {p['rmse']:.3f}{mark}"

    def regressions(case):
        metrics = case["arms"]["protected"]["metrics"] or {}
        reference = metrics.get("reference") or {}
        events = reference.get("event_regressions")
        return len(events) if events is not None else "—"

    names = _arms(cases[0])
    return _table(
        ["Parent", *[ARMS[k][0] for k in names], "Events worse", "Retained"],
        [
            [
                c["parent_id"],
                *[response(c["arms"][n]) for n in names],
                regressions(c),
                ARMS[c["selected"]][0] if c["selected"] else "—",
            ]
            for c in cases
        ],
    )


def _headline(cases: list[dict]) -> str:
    """Summarize the paired comparison on the identical calibrated requests."""
    if not cases:
        return ""
    n = len(cases)
    rates = {
        k: f"{sum(c['arms'][k]['passed'] for c in cases)}/{n}" for k in _arms(cases[0])
    }
    return (
        f'<p class="lead">The calibrated insulin models passed the response '
        f"and eligibility checks in <b>{rates['start']}</b> cases at the "
        f"supplied start, <b>{rates['pooled']}</b> after pooled fitting, "
        f"<b>{rates['constrained']}</b> with constraints, and "
        f"<b>{rates['protected']}</b> when the fit also protected the response.</p>"
    )


def _illustration(root: Path, candidates: list[dict]) -> str:
    """Compare objectives where both searches satisfy the local reliability rule."""
    from matplotlib.figure import Figure

    qualified = [
        c
        for c in candidates
        if all(c["arms"][a]["reliable"] for a in ("constrained", "protected"))
    ]
    if len(qualified) != 1:
        return ""
    case = qualified[0]
    names = ("constrained", "protected")
    pairs = [case["arms"][k]["metrics"]["pairs"][0] for k in names]
    first = pairs[0]
    base = first["series"]
    t = base["time"]
    peak = first["peak_time"]
    fig = Figure(figsize=(10.2, 4.1), facecolor="white")
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.23, top=0.72, wspace=0.24)
    axes = fig.subplots(1, 2)
    ink = "#142d46"
    fig.text(
        0.03,
        0.91,
        f"{case['parent_id']}    /    Insulin response on matched training events",
        color=ink,
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.03,
        0.84,
        "Same equations and numerical constraints. Only the objective changes.",
        color="#495b69",
        fontsize=10,
    )
    entries = [
        ("Observed", base, "observed", ink, (0, (3, 2))),
        ("Whole trajectories", pairs[0]["series"], "predicted", "#bb481b", "-"),
        (
            "Whole trajectories + matched difference",
            pairs[1]["series"],
            "predicted",
            "#007669",
            "-",
        ),
    ]
    for ax, title in zip(
        axes,
        [f"Insulin on {first['on']}", f"Difference · {first['on']} - {first['off']}"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=11, color=ink, pad=8)
        ax.set_xlabel("Time (min)", fontsize=9)
        ax.set_ylabel("pmol/L", fontsize=9)
        ax.tick_params(axis="both", labelsize=8, colors="#40566c", length=0, pad=5)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdccd5")
        ax.grid(axis="y", color="#dce4e7", lw=0.65)
        ax.set_axisbelow(True)
        ax.axvline(peak, ls=":", color="#8294a3", lw=1)
    axes[1].axhline(0, color="#a1b2bf", lw=0.8)
    for label, data, field, color, style in entries:
        on, off = data[field + "_on"], data[field + "_off"]
        delta = [a - b for a, b in zip(on, off, strict=True)]
        kwargs = {
            "color": color,
            "linestyle": style,
            "lw": 1.9,
            "zorder": 4 if field == "observed" else 3,
        }
        axes[0].plot(t, on, label=label, **kwargs)
        axes[1].plot(t, delta, **kwargs)
    axes[0].set_xlim(t[0], t[-1])
    axes[1].set_xlim(t[0], min(t[-1], 3 * peak))
    axes[1].text(
        0.97,
        0.95,
        f"At {peak:g} min\nObserved   {first['observed']:+.2f}\n"
        f"Whole   {first['predicted']:+.2f}\nMatched   {pairs[1]['predicted']:+.2f}",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=ink,
        linespacing=1.4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.97},
    )
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        frameon=False,
        ncol=3,
        fontsize=9,
    )
    fig.savefig(root / "insulin-response.png", dpi=160)
    return (
        '<figure style="margin:22px 0"><img src="insulin-response.png" '
        'style="width:100%" alt="Insulin on matched training events">'
        "<figcaption>The only calibrated case where both constrained objectives "
        "passed the two-start reliability check. The right panel zooms in on "
        "the response. Supplied auxiliary histories also differ.</figcaption></figure>"
    )


def _gains(root: Path, cases: dict, frozen: dict) -> str:
    """Trace the sustained contribution of the declared two-term repair."""
    if not (root / "fits").exists():
        return ""
    rows = []
    for key, case in sorted(cases.items()):
        if case["start"] != "warm" or case["form"] != "both":
            continue
        saved = sealed_read(root / "fits" / f"{key}.json")
        if saved["artifact_sha256"] != frozen["fits"][key]:
            raise ValueError("Different calibrated receipt")
        arms = saved["result"]["arms"]
        gains = []
        for label in _arms(case):
            fit = arms[label]["fit"]
            if not fit:
                gains.append("—")
                continue
            p = fit["parameters"]
            a, b = p["revisionGain0"], p["revisionGain1"]
            gains.append(f"{a:+.3f} / {b:+.3f} / {a + b:+.3f}")
        rows.append([case["parent_id"], *gains])
    if not rows:
        return ""
    return (
        "<h3>How the added terms change under sustained input</h3>"
        "<p>Each cell shows the direct gain a, the filtered gain b and their "
        "sum. For an input u and a filter with τ dZ/dt = u - Z, the added "
        "term in the insulin equation is a u + b Z. Under a sustained "
        "input it approaches (a + b) u. Other terms, including feedback, "
        "also contribute to the full model response.</p>"
        + _table(["Parent", "Calibrated", "Pooled", "Constrained", "Protected"], rows)
    )


def render(root: Path) -> Path:
    """Rebuild an offline report and CSV, without access to any dataset."""
    summary = sealed_read(root / "summary.json")
    frozen = sealed_read(root / "frozen.json")
    if (
        summary["frozen"] != frozen["artifact_sha256"]
        or frozen["plan"] != sealed_read(root / "plan.json")["artifact_sha256"]
        or frozen["fits"].keys() != summary["results"].keys()
    ):
        raise ValueError("Different frozen decisions")
    groups = defaultdict(list)
    seen = set()
    for _, case in sorted(summary["results"].items()):
        key = (case["start"], case["task"])
        if key[1] == "t2-easy" and case["changed_input_events"]:
            raise ValueError("Different T2 intervention coverage")
        expected = {"pooled", "constrained", "protected"}
        if key[0] == "warm":
            expected.add("start")
        identity = (key, case["panel"], case["parent_id"], case["form"])
        if identity in seen or set(case["arms"]) != expected:
            raise ValueError("Duplicate structure or different arm set")
        seen.add(identity)
        groups[key].append(case)
    sections = {
        ("warm", "t2-easy"): ("Calibrated T2", "warm"),
        ("cold", "t2-easy"): ("T2 from ordinary starts", "cold"),
        ("cold", "cstr-easy"): ("Reactor controls", "controls"),
    }
    if not groups or not groups.keys() <= sections.keys():
        raise ValueError("Unexpected result groups")
    links, parts, entries = [], [], []
    for key, (title, anchor) in sections.items():
        if key not in groups:
            continue
        cases = groups[key]
        links.append(f'<a href="#{anchor}">{title}</a>')
        parts.append(f'<section id="{anchor}"><h2>{title}</h2>')
        if anchor == "warm":
            parts.extend(
                [
                    "<p>Each fit shows the predicted difference at minute 44 and "
                    "the RMSE of the paired response, both in pmol/L. An asterisk "
                    "flags a failed qualification or a missed response. Events worse "
                    "counts fitting events on which the protected refit raised "
                    "NMSE by more than 10% relative to the parent.</p>",
                    _warm(cases),
                    _gains(root, summary["results"], frozen),
                    "<p>The calibrated starts include a previous parent fit and "
                    "extra optimization of the added coefficients. These same "
                    "structures are also included in the ordinary starts below.</p>",
                ]
            )
        if anchor == "controls":
            parts.append(
                "<p>The parent models already captured the measured differences "
                "through supplied jacket temperature. A small error here gives "
                "little evidence for an additional jacket-feed term. The "
                "requirement to use the declared input remains separate.</p>"
            )
        parts.append(_overview(cases))
        parts.extend(
            _case(case, entries, anchor == "warm" and i == 0)
            for i, case in enumerate(cases)
        )
        parts.append("</section>")
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Do joint fits preserve a measured response?</title><style>{STYLE}</style>
    <main><header>PHASE C &nbsp; / &nbsp; MODEL REVISION / TRAINING ONLY</header>
    <h1>Do joint fits preserve a measured response?</h1>
    <nav>{"".join(links)}<a href="pairs.csv">Download pair measurements</a></nav>
    {_headline(groups.get(("warm", "t2-easy"), []))}
    {_illustration(root, groups.get(("warm", "t2-easy"), []))}
    <p class="warning">All T2 responses come from a single fitting contrast between
    train_015 and train_003. Endogenous glucose production and tissue glucose also
    change. None of the omitted T2 events tests a new infusion. The overlapping
    folds and related equations are dependent comparisons.</p>
    <p><b>Pooled</b> fits the whole trajectories. <b>Constrained</b> also bounds
    the added filter timescale and solves for a feasible output intercept where
    possible. <b>Protected</b> adds a penalty on errors in the measured difference
    between events, emphasizing its largest excursion. Direct terms respond to
    the current input. Filtered terms use a memory. Combined models use both.</p>
    <p>Each request counts once per fit. A pass requires an eligible fit and a
    paired RMSE within 50% of the observed RMS difference, with at most 20%
    error at its largest absolute change, on every pair. The reliability column
    reports a separate numerical check across two starts. Medians cover only
    passes with successful omitted replay, so the compared subsets may differ.</p>
    <p>Each model lists the provisional fit selected by training NMSE among
    passes. A calibrated model keeps its original start unless a refit improves
    paired error over its parent and keeps every event within 10% of the
    parent's NMSE. The ordinary starts use no parent scores for selection.</p>
    <p>Expand a model to see all available curves, including diagnostic fits.
    The vertical guide marks the largest observed difference. The input-only
    curve changes just the driver in the first event to the second schedule and
    subtracts this forecast from the original forecast. All other histories
    stay fixed. This is a model prediction without a measured counterpart.</p>
    <p class="caption">Time runs horizontally, in minutes for T2. Absolute peak
    times refer to the first event. Path indicates a fitted route from the input
    to the nominated target. Stops match counts optimizer endpoints agreeing
    with retained feasible parameters. U - Uii is in mg/kg/min.</p>
    {"".join(parts)}
    <footer>Frozen training decisions · {escape(summary["frozen"])}</footer>
    </main></html>"""
    with (root / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    path = root / "REPORT.html"
    path.write_text(doc, encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(render(parser.parse_args().root))
