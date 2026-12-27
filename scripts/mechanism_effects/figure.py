"""Editorial illustrations, drawn only after selection and all effect calculations."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#122e3e"
TEXT = "#465f70"
GRID = "#dbe4e8"
TEAL = "#007265"
BLUE = "#175f9c"
RUST = "#a33e25"


def labels():
    return json.loads(Path(__file__).with_name("exhibits.json").read_text())


def pick(x):
    """Choose an illustration by the smaller of the two directional extrema."""
    return int(np.argmax(np.minimum(x.max(axis=1), -x.min(axis=1))))


def sample(series, k, slot, source, target):
    record = series[k]["models"][slot]["trace"]
    (hit,) = [
        r for r in record["rows"] if (r["source"], r["target"]) == (source, target)
    ]
    return {
        q: np.split(np.asarray(v), np.cumsum(record["sizes"])[:-1])
        for q, v in hit["series"].items()
    }


def example(data, series, k, source, target):
    (slot,) = [s for s, r in data["cases"][k]["models"].items() if r["selected"]]
    x = sample(series, k, slot, source, target)
    i = pick(np.array([[v[1:].max(), v[1:].min()] for v in x["free"]]))
    event = series[k]["events"][i]
    values = {q: rows[i] for q, rows in x.items()}
    return event, values


def axes(fig, box, title, subtitle):
    x, y, _w, h = box
    fig.text(x, y + h + 0.056, title, color=INK, size=14, weight="bold")
    fig.text(x, y + h + 0.025, subtitle, color=TEXT, size=10.8)
    ax = fig.add_axes(box)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, colors=TEXT, length=0, pad=7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(color=GRID, lw=0.65)
    ax.axhline(0, color="#8398a1", lw=0.9)
    ax.margins(x=0, y=0.1)
    return ax


def encode(fig):
    sink = io.BytesIO()
    FigureCanvasAgg(fig).print_png(sink, metadata={"Software": "Autoformalism"})
    return sink.getvalue()


def comparison(data, series):
    """Compare hidden effects on rates with level responses, always on separate axes."""
    pair = labels()["pairs"]
    e, x = example(data, series, *pair["controlled"])
    f, y = example(data, series, *pair["opposition"])
    fig = Figure(figsize=(13, 8.7), facecolor="white", dpi=148)
    fig.text(
        0.069,
        0.944,
        "What changes when the whole system can respond?",
        weight="bold",
        color=INK,
        size=22,
    )
    fig.text(
        0.069,
        0.905,
        "A small sustained increase in a supplied input  /  Selected models"
        "  /  Training schedules",
        size=12,
        color=TEXT,
    )
    a = axes(
        fig,
        (0.069, 0.567, 0.404, 0.21),
        "A   The hidden pool raises the ADP rate",
        f"Glycolysis  ·  {e['trajectory_id']}  ·  F6P supply raised, ADP held",
    )
    b = axes(
        fig,
        (0.565, 0.567, 0.404, 0.21),
        "B   The ADP level response changes sign",
        "Same input change and time range  ·  All states free",
    )
    c = axes(
        fig,
        (0.069, 0.191, 0.404, 0.21),
        "C   Blocking the phase response",
        f"Josephson junction  ·  {f['trajectory_id']}  ·  Bias current raised",
    )
    d = axes(
        fig,
        (0.565, 0.191, 0.404, 0.21),
        "D   What the phase contributes",
        "Voltage response with phase free minus the held response",
    )
    for ax, t, v, tone in [
        (a, e["time"], x["via"], TEAL),
        (b, e["time"], x["free"], BLUE),
        (c, f["time"], y["free"], BLUE),
        (d, f["time"], y["contrast"], RUST),
    ]:
        ax.plot(t, v, color=tone, lw=1.85)
        ax.fill_between(t, 0, v, color=tone, alpha=0.09)
    c.plot(f["time"], y["frozen"], ls=(0, (5, 3)), color=INK, lw=1.6)
    c.legend(
        [c.lines[2], c.lines[1]],
        ["Phase held to reference", "Phase free"],
        ncol=2,
        loc="lower right",
        framealpha=0.95,
        edgecolor="none",
        fontsize=9.5,
        labelcolor=TEXT,
    )
    for ax in (c, d):
        ax.set_xlabel("Elapsed time", labelpad=7, color=TEXT)
    tmin = np.argmin(x["free"])
    for ax, key, tone in ((a, "via", TEAL), (b, "free", BLUE)):
        ax.scatter(
            e["time"][tmin],
            x[key][tmin],
            s=41,
            color=tone,
            edgecolors="white",
            zorder=6,
        )
        ax.axvline(e["time"][tmin], color=TEXT, lw=0.8, ls=(0, (2, 3)))
    fig.text(
        0.069,
        0.068,
        "The dots mark the same instant. The upper panels measure changes in"
        " different quantities. The lower panels share voltage units.",
        color=TEXT,
        size=10.5,
    )
    fig.text(
        0.069,
        0.039,
        "Vertical axes show sensitivities in scaled units."
        " Each schedule illustrates the strongest two-sided response in its model.",
        color=TEXT,
        size=10.5,
    )
    return encode(fig)


def rivalry(data, series):
    k, source, target = labels()["pairs"]["self"]
    models = data["cases"][k]["models"]
    (selected,) = [s for s, r in models.items() if r["selected"]]
    (other,) = [s for s, r in models.items() if "review" in r and s != selected]
    fig = Figure(figsize=(12.4, 5.4), facecolor="white", dpi=148)
    fig.text(
        0.068,
        0.887,
        "Does sustained perception weaken itself?",
        color=INK,
        weight="bold",
        size=21,
    )
    fig.text(
        0.068,
        0.822,
        "Binocular rivalry   /   Left percept   /   Hidden contribution"
        " to its rate across 16 training schedules",
        size=11.8,
        color=TEXT,
    )
    for offset, model, title, scale, tone, units in [
        (0.0, selected, "Selected model", 1.0, TEAL, "Rate sensitivity"),
        (
            0.497,
            other,
            "Competing model",
            1e5,
            RUST,
            "Rate sensitivity, scaled by 100,000",
        ),
    ]:
        ax = axes(
            fig, (0.068 + offset, 0.246, 0.402, 0.406), title + "   ·   " + model, units
        )
        rows = sample(series, k, model, source, target)["via"]
        for ev, x in zip(series[k]["events"], rows, strict=True):
            ax.plot(ev["time"], x * scale, color=tone, lw=1.1, alpha=0.67)
        ax.set_xlabel("Elapsed time", labelpad=6, color=TEXT)
    fig.text(
        0.068,
        0.062,
        "The left-hand curves coincide. The competitor reinforces the left percept"
        " very weakly. Its vertical axis is magnified to show the sign.",
        size=10.5,
        color=TEXT,
    )
    return encode(fig)
