"""Retrospective visual comparison of one revision trigger across two specifications."""

from __future__ import annotations

import io
from itertools import combinations
from textwrap import wrap

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from scripts.process_evidence import figure, interpret

from . import comparison, ledger

REF = "control/primary"
PLUS = comparison.PRIMARY
INK = "#152d49"
MUTED = "#4a6177"
BLUE = "#0b64a5"
AMBER = "#bb530d"
GREEN = "#006a5b"


def triggers(s):
    """Only label selected revisions traceable to one specific hypothesis."""
    if len(s["targets"]) != 1:
        return {}
    out = {}
    for mode in ledger.MODES:
        a = s["analysis"][mode]
        chosen = a["delta"]["origins"]
        if len(chosen) != 1:
            return {}
        for c in a["scope"]["clauses"]:
            k = c["kind"]
            if k in interpret.TRIGGERS and list(interpret.identity(c)) == chosen[0]:
                out.setdefault(k, {})[mode] = c
    return {k: d for k, d in out.items() if len(d) == 2}


def examples(systems):
    """Illustrate contrasting interpretations of a common mechanism after scoring."""
    options = []
    for a, b in combinations(systems, 2):
        left, right = triggers(a), triggers(b)
        for k in sorted(left.keys() & right.keys()):
            distinct = sum(
                left[k][m]["role"] != right[k][m]["role"] for m in ledger.MODES
            )
            gain = sum(
                s["table"][REF]["validation"] - s["table"][PLUS]["validation"]
                for s in (a, b)
            )
            options.append(
                (
                    (-distinct, -gain, k, a["system"], b["system"]),
                    k,
                    [(a, left[k]), (b, right[k])],
                )
            )
    if not options:
        return None
    _, key, cases = min(options, key=lambda row: row[0])
    return key, cases


def _plot(ax, s, obs):
    y = s["targets"][0]
    t = obs["clock"]
    u, v = (s["table"][arm]["key"] for arm in (REF, PLUS))
    ax.plot(t, obs["models"][u][y], color=AMBER, lw=1.8, ls="--")
    ax.plot(t, obs["models"][v][y], color=BLUE, lw=2.1)
    ax.plot(
        t,
        obs["measurements"][y],
        ls="none",
        marker="o",
        ms=3.6,
        markevery=max(1, len(t) // 25),
        color=INK,
        mec="white",
        mew=0.45,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dee5e9", lw=0.7)
    ax.margins(x=0.03, y=0.09)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    ax.tick_params(length=0, pad=4, labelsize=8.5, colors=MUTED)
    ax.set_title(
        figure.short(obs["name"]),
        fontsize=10.5,
        color=MUTED,
        loc="left",
        pad=9,
        parse_math=False,
    )


def draw(data: dict):
    sample = examples(data["systems"])
    if sample is None:
        return None
    kind, pairs = sample
    f = Figure(figsize=(13.9, 9.0), dpi=132, facecolor="white")
    canvas = FigureCanvasAgg(f)

    def write(x, y, s, n=11, *, color=INK, strong=False, right=False, **kwargs):
        f.text(
            x,
            y,
            s,
            fontsize=n,
            weight="bold" if strong else "normal",
            color=color,
            ha="right" if right else "left",
            parse_math=False,
            **kwargs,
        )

    def line(y):
        f.add_artist(
            Line2D(
                [0.041, 0.966], [y, y], transform=f.transFigure, lw=0.9, color="#cad5dc"
            )
        )

    title = {"shared_loss": "joint consumption"}.get(kind, kind.replace("_", " "))
    write(0.041, 0.947, f"When is {title} required?", 22, strong=True)
    write(
        0.041,
        0.906,
        "All validation events per system   /   Lower NMSE is better",
        11.5,
        color=MUTED,
    )
    handles = [
        Line2D([], [], ls="none", marker="o", color=INK, ms=4),
        Line2D([], [], color=AMBER, lw=2, ls="--"),
        Line2D([], [], color=BLUE, lw=2.4),
    ]
    f.legend(
        handles,
        ["Observed", "Refit", "Revision"],
        frameon=False,
        bbox_to_anchor=(0.97, 0.986),
        loc="upper right",
        ncol=3,
        fontsize=11,
        labelcolor=INK,
        columnspacing=1.8,
    )
    for i, (s, claims) in enumerate(pairs):
        top = 0.837 - 0.393 * i
        line(top + 0.046)
        name = s["targets"][0].replace("_", " ")
        tags = [claims[m]["role"] for m in ledger.MODES]
        mean = [s["table"][p]["validation"] for p in (REF, PLUS)]
        write(0.041, top, f"{s['system']}   /   {name}", 15, strong=True)
        write(
            0.964,
            top,
            f"Mean NMSE    {mean[0]:.5g}   →   {mean[1]:.5g}",
            13,
            strong=True,
            right=True,
            color=GREEN,
        )
        quote = claims["paired"]["quote"].lstrip("-*• ")
        write(
            0.041,
            top - 0.037,
            "\n".join(wrap("“" + quote + "”", 110, max_lines=2, placeholder="…")),
            10.8,
            va="top",
        )
        write(
            0.964,
            top - 0.039,
            "Two questions     " + tags[0],
            10.8,
            color=MUTED,
            right=True,
        )
        write(
            0.964,
            top - 0.062,
            "Direct reading     " + tags[1],
            10.8,
            color=MUTED,
            right=True,
        )
        review = [
            c["reference"]
            for c in data.get("clauses", {}).get("claims", {}).get("rows", [])
            if c["key"] == s["key"]
            and interpret.identity(c) == interpret.identity(claims["paired"])
        ]
        if review:
            (status,) = review
            v = "optional" if status in {"permitted", "unstated"} else status
            write(
                0.964,
                top - 0.085,
                "Orion review     " + v,
                10.8,
                strong=True,
                color=INK,
                right=True,
            )
        n = len(s["validation"])
        for j, obs in enumerate(s["validation"]):
            ax = f.add_axes(
                [0.067 + (0.937 / n) * j, top - 0.304, 0.937 / n - 0.049, 0.165]
            )
            _plot(ax, s, obs)
    line(0.081)
    write(
        0.041,
        0.050,
        "Horizontal axis   Elapsed time in task units.    "
        "Vertical axis   Measured output.    "
        "Axes vary by event. Dots sample the recorded curve.",
        10.1,
        color=MUTED,
    )
    write(
        0.041,
        0.024,
        "Examples selected after scoring. Labels are AI readings of the public text. "
        "Fixed parameters, measured starts and supplied inputs were used.",
        10.1,
        color=MUTED,
    )
    out = io.BytesIO()
    canvas.print_png(out, metadata={"Software": "Autoformalism"})
    return out.getvalue()
