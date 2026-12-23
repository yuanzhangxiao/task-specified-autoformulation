"""Generate review figures after scoring. Examples never enter model selection."""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.report import _publish

from . import collection, design

INK = "#16343e"
SECOND = "#007571"
FIRST = "#b24e1c"
MUTE = "#49656d"
LIGHT = "#dce6e4"
FONT = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTE,
    "xtick.color": MUTE,
    "ytick.color": MUTE,
    "axes.edgecolor": LIGHT,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.left": False,
    "legend.frameon": False,
    "axes.axisbelow": True,
    "svg.hashsalt": "phase-c-paired",
}
LABELS = {
    "parent__frozen": "Parent → frozen",
    "refit__frozen": "Refit only → frozen",
    "coefficients__equations": "Add equation terms",
    "no_route__frozen": "Allow graph changes",
    "unprotected__frozen": "Protect features",
    "frozen__extra": "One more pass",
    "frozen__first_20b": "20B only in round 1",
    "frozen__last_20b": "20B only in round 2",
}


def _label(name: str) -> str:
    words = name.removeprefix("phase_c_")
    for text in [
        "unknown_device_mechanism_",
        "controlled_reactor_mechanism_",
        "system_task_",
        "system_",
        "dalla_man_",
        "obfuscated_",
    ]:
        words = words.replace(text, "")
    return (
        re.sub(r"_(?:(?:rates|reset)_)?v\d+$", "", words)
        .replace("_", " ")
        .title()
        .replace("Cstr", "CSTR")
    )


def _new(title: str, subtitle: str, height: float) -> Figure:
    fig = Figure(figsize=(14, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.053, 1 - 0.39 / height, title, size=20, weight="bold")
    fig.text(0.054, 1 - 0.69 / height, subtitle, size=11, color=MUTE)
    return fig


def _title(ax, label: str, detail: str) -> None:
    ax.text(0, 1.13, label, transform=ax.transAxes, weight="bold", size=12)
    ax.text(0, 1.03, detail, transform=ax.transAxes, color=MUTE, size=9.6)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9.5)


def _legend(fig, y: float, left: str, right: str) -> None:
    handles = [
        Line2D([], [], lw=2.2, color=c, linestyle=ls, label=label)
        for c, ls, label in (
            (INK, ":", "Observed"),
            (FIRST, "--", left),
            (SECOND, "-", right),
        )
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, y),
        ncol=3,
        handlelength=3,
        columnspacing=3,
        fontsize=10,
    )


def _plot(ax, time, curves: list, unit: str, *, label: str = "Time") -> None:
    for k, col, lw, ls in (
        (1, FIRST, 2.6, "--"),
        (2, SECOND, 2.0, "-"),
        (0, INK, 2, ":"),
    ):
        ax.plot(time, curves[k], lw=lw, color=col, linestyle=ls)
    ax.set_xlim(time[0], time[-1])
    ax.grid(axis="y", color=LIGHT, linewidth=0.8)
    ax.set_ylabel(unit)
    ax.set_xlabel(label)
    ax.margins(y=0.09)


def _curves(series: list, e: dict, target: str, a: str, b: str) -> list:
    ids_ = [e["observed"][target], e["forecasts"][a][target], e["forecasts"][b][target]]
    return [np.asarray(series[k]) for k in ids_]


def extremes(data: dict) -> tuple:
    """Show the best and worst changes at the scored output and event level."""
    scores = data["analysis"]["val"]["arms"]
    options = []
    for key in data["cases"]:
        both = [scores[k]["tasks"][key]["events"] for k in ("parent", "frozen")]
        for j, (a, b) in enumerate(zip(*both, strict=True)):
            for y, before in a["loss"].items():
                after = b["loss"][y]
                options.append((after - before, len(key), key, j, y, before, after))
    return tuple(
        min(options, key=lambda x, s=sign: (s * x[0], x[1], x[2:])) for sign in (1, -1)
    )


def summary(data: dict) -> Figure:
    study = data["analysis"]
    v = study["val"]
    results = [v["pairs"][k]["subsets"]["all"] for k in LABELS]
    changes = [100 * r["relative"] for r in results]
    mean = v["arms"]["frozen"]["overall"]
    fig = _new(
        "Revision across the full validation panel",
        f"{mean['variants']} presentations · {mean['panels']} training panels · "
        f"{mean['event_summary']['events']} events per policy · No test data",
        8.65,
    )
    a = fig.add_axes([0.195, 0.544, 0.332, 0.283])
    b = fig.add_axes([0.61, 0.544, 0.331, 0.283])
    _title(
        a,
        "Change in mean validation NMSE",
        "Relative to each reference. Lower is better.",
    )
    _title(
        b,
        "Complete validation features",
        "Gross transitions on the same events and targets",
    )
    ix = np.arange(len(changes))
    pad = max(0.01, max(map(abs, changes)) * 0.065)
    for ax in [a, b]:
        ax.axvline(0, color="#8da3a6", linewidth=1)
        ax.set_yticks(ix, list(LABELS.values()) if ax is a else [])
        ax.set_ylim(len(ix) - 0.5, -0.5)
        ax.grid(axis="y", color="#edf0f0")
        ax.set_xticks([])
        ax.spines.bottom.set_visible(False)
    for i, x in enumerate(changes):
        color = SECOND if x < 0 else FIRST if x > 0 else MUTE
        a.barh(i, x, height=0.5, color=color)
        a.text(
            x + (-pad if x < 0 else pad),
            i,
            f"{x:+.2f}%" if x else "0%",
            ha="right" if x < 0 else "left",
            va="center",
            color=color,
            fontsize=9.4,
        )
        m = results[i]["changes"]["feature"]
        for value, col, sign in ((m["lost"], FIRST, -1), (m["gained"], SECOND, 1)):
            b.barh(i, sign * value, height=0.46, color=col)
            b.text(
                sign * (value + 0.4),
                i,
                f"{value} {'lost' if sign < 0 else 'gained'}",
                ha="left" if sign > 0 else "right",
                va="center",
                color=col,
                fontsize=9.3,
            )
    a.set_xlim(min(0, min(changes)) - 6.5 * pad, max(0, max(changes)) + 5 * pad)
    mx = max([r["changes"]["feature"][t] for t in ["gained", "lost"] for r in results])
    b.set_xlim(-mx - 6, mx + 6)
    _legend(fig, 0.483, "Constructed parent", "Frozen method")
    for i, (_, _, name, j, target, x, y) in enumerate(extremes(data)):
        ax = fig.add_axes([0.083 + i * 0.49, 0.132, 0.392, 0.254])
        case = data["cases"][name]
        e = case["val"]["events"][j]
        title = ["Largest drop in error", "Largest rise in error"][i]
        _title(
            ax,
            title + f"    ·    {x:.4g} → {y:.4g}",
            f"{_label(name)}    /    {e['id']}    /    {target}",
        )
        _plot(
            ax,
            data["series"][e["time"]],
            _curves(data["series"], e, target, "parent", "frozen"),
            case["units"][target] or "Value",
        )
    fig.text(
        0.053,
        0.028,
        "Bottom panels show extreme changes in single-output event NMSE. "
        "The averages above weight each presentation equally. "
        "Examples were selected after scoring.",
        fontsize=9.3,
        color=MUTE,
    )
    return fig


def examples(data: dict) -> dict:
    """Pick documented training illustrations without naming an input or task."""
    timing, response = [], []
    for name, case in data["cases"].items():
        train = case["train"]
        for i, e in enumerate(train["events"]):
            for target in case["targets"]:
                first, second = (
                    e["criteria"][k][target]["checks"]
                    for k in ("frozen", "unprotected")
                )
                for term in ("high_time", "low_time"):
                    if term not in first or not first[term]["ok"] or second[term]["ok"]:
                        continue
                    v = second[term]
                    if v["predicted"] is None or v["tolerance"] <= 0:
                        continue
                    ratio = abs(v["predicted"] - v["observed"]) / v["tolerance"]
                    timing.append((-ratio, len(name), name, i, target, term))
        for q in train["contrasts"]["frozen"]:
            if not q["mandatory"] or q["adequate"]:
                continue
            r = next(
                w
                for w in train["contrasts"]["unprotected"]
                if all(w[k] == q[k] for k in ("driver", "on", "off", "target"))
            )
            if r["adequate"]:
                response.append((q["rmse"] - r["rmse"], name, q, r))
    if not timing or not response:
        return {}
    _, _, name, i, y, t = min(timing)
    _, k, q, r = max(response, key=lambda x: x[0])
    return {"timing": (name, i, y, t), "response": (k, q, r)}


def protection(data: dict, selected: dict) -> Figure:
    fig = _new(
        "A tradeoff hidden by mean error",
        "Training curves with and without protection of individual features. "
        "Other checks remain in force.",
        6.1,
    )
    _legend(fig, 0.806, "Protected, frozen method", "Without the veto")
    time_ax = fig.add_axes([0.076, 0.305, 0.397, 0.37])
    delta_ax = fig.add_axes([0.568, 0.305, 0.39, 0.37])
    name, i, y, t = selected["timing"]
    a, b = "frozen", "unprotected"
    case = data["cases"][name]
    e = case["train"]["events"][i]
    time = data["series"][e["time"]]
    unit = case["units"][y] or "Value"
    _title(
        time_ax, "A lost timing check", f"{_label(name)}    /    {e['id']}    /    {y}"
    )
    curves = _curves(data["series"], e, y, a, b)
    _plot(time_ax, time, curves, unit)
    x, z = (e["criteria"][arm][y]["checks"][t] for arm in (a, b))
    time_ax.axvspan(
        x["observed"] - x["tolerance"],
        x["observed"] + x["tolerance"],
        alpha=0.1,
        color=SECOND,
    )
    for values, item, color in zip(curves[1:], (x, z), (FIRST, SECOND), strict=True):
        time_ax.scatter(
            [item["predicted"]],
            [np.interp(item["predicted"], time, values)],
            s=35,
            c=color,
            zorder=5,
        )
    scores = data["analysis"]["train"]["arms"]
    err = [scores[q]["tasks"][name]["events"][i]["loss"][y] for q in (a, b)]
    fig.text(
        0.076,
        0.14,
        f"Observed time {x['observed']:g} ± {x['tolerance']:g}  ·  "
        f"Forecast {x['predicted']:g} → {z['predicted']:g}\n"
        f"Output NMSE {err[0]:.6f} → {err[1]:.6f}. Shading marks the allowed window.",
        size=10,
        linespacing=1.5,
    )
    name, q, r = selected["response"]
    case = data["cases"][name]
    y = q["target"]
    events = {e["id"]: e for e in case["train"]["events"]}
    on, off = events[q["on"]], events[q["off"]]
    if on["time"] != off["time"]:
        raise ValueError("Unmatched intervention clocks")
    diff = np.subtract(
        _curves(data["series"], on, y, a, b), _curves(data["series"], off, y, a, b)
    )
    _title(
        delta_ax,
        "A newly recovered response",
        f"{_label(name)}    /    {q['on']} - {q['off']}    /    {y}",
    )
    _plot(
        delta_ax, data["series"][on["time"]], diff, "Δ " + (case["units"][y] or "value")
    )
    delta_ax.axvline(q["peak_time"], color=MUTE, linewidth=0.8)
    fig.text(
        0.568,
        0.14,
        f"At t = {q['peak_time']:g}, measured Δ {q['observed']:.3f}  ·  "
        f"Forecast {q['predicted']:.3f} → {r['predicted']:.3f}\n"
        f"Waveform RMSE {q['rmse']:.3f} → {r['rmse']:.3f}. Other varying signals — "
        f"{', '.join(q['changed_auxiliaries']) or 'none'}.",
        size=10,
        linespacing=1.5,
    )
    fig.text(
        0.053,
        0.044,
        "These are examples from different presentations. "
        "Removing the veto can change the search before a final repair is offered. "
        "The right panel is a paired difference.",
        size=9.4,
        color=MUTE,
    )
    return fig


def graphics(data: dict) -> dict[str, bytes]:
    with matplotlib.rc_context(FONT):
        figs = {"HIGHLIGHTS": summary(data)}
        selected = examples(data)
        if selected:
            figs["PROTECTION"] = protection(data, selected)
        assets = {}
        for name, figure in figs.items():
            for ext in ("png", "svg"):
                output = io.BytesIO()
                figure.savefig(output, format=ext, dpi=150, metadata={"Date": None})
                assets[name + "." + ext] = output.getvalue()
            figure.clear()
        return assets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--out", type=Path, default=design.OUTPUT / "review")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for key, value in graphics(collection.read(args.collection)).items():
        _publish(args.out, key, value)
        hashes[key] = ids.sha(args.out / key)
    print(hashes)
