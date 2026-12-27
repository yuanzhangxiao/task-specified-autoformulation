"""Illustrate missed absolute recovery hidden by a change in the matched control.

Post-decision use only. Plot all such paired training events recovered by the
revision, without choosing a system name, input label or threshold.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import figure, report, verify_package


def pairs(spec: dict, policy: str) -> dict:
    """Index matched training comparisons, independent of input presentation order."""
    key = spec["table"][policy]["key"]
    result = {}
    for grade in spec["trials"][key]["grades"]:
        if grade["kind"] != "adaptation":
            continue
        for step in grade["pairs"]:
            if not step["supported"]:
                continue
            code = (
                grade["source"],
                grade["target"],
                *(step[n] for n in ("on", "off", "start", "plateau", "end")),
            )
            if code in result and result[code] != step:
                raise ValueError("Inconsistent repeated comparison")
            result[code] = step
    return result


def changes(on, off, start: int) -> tuple:
    """Departures from each event's own pre-intervention value."""
    actual = on - on[start]
    return on, actual, actual - (off - off[start])


def examples(s: dict):
    """Keep both the refit and revision fixed and reproduce the audited endpoints."""
    before, after = figure.CONTROL, figure.PRIMARY
    initial, final = pairs(s, before), pairs(s, after)
    if set(initial) != set(final):
        raise ValueError("Changed comparison cohort")
    for code, refit in sorted(initial.items()):
        if (
            refit["predicted_issues"] != ["absolute_no_return"]
            or final[code]["status"] != "consistent"
        ):
            continue
        source, target, on, off, start, held, end = code
        label = s["aliases"][target]
        event, control = (s["training"][i] for i in (on, off))
        t = event["clock"]
        if t != control["clock"] or not 0 <= start < held <= end < len(t):
            raise ValueError("Mismatched training clocks")
        traces = []
        for policy, record in ((None, refit), (before, refit), (after, final[code])):

            def values(row, arm=policy, target_label=label):
                obj = (
                    row["measurements"]
                    if arm is None
                    else row["models"][s["table"][arm]["key"]]
                )
                y = np.array(obj[target_label], float)
                if len(y) != len(row["clock"]) or not np.isfinite(y).all():
                    raise ValueError("Invalid trajectory")
                return y

            series = changes(values(event), values(control), start)
            for view, v in zip(("absolute", "controlled"), series[1:], strict=True):
                check = record["observed" if policy is None else "predicted"][view]
                peak = held + np.argmax(abs(v[held : end + 1]))
                if (
                    len(v) != len(t)
                    or not np.isfinite(v).all()
                    or not np.allclose(
                        [v[peak], v[end]],
                        [check["height"], check["tail"]],
                        atol=1e-10,
                        rtol=1e-9,
                    )
                ):
                    raise ValueError(
                        "Recovery evidence differs from plotted trajectories"
                    )
            traces.append([v[: end + 1] for v in series])
        yield {
            "on": event["name"],
            "off": control["name"],
            "time": t[: end + 1],
            "move": t[held],
            "target": label,
            "source": s["aliases"][source],
            "step": refit["step"],
            "lines": traces,
        }


def draw(tag: str, rows: list[dict]) -> bytes:
    """Use a common axis scale for both types of change in each row."""
    height = 2.10 + 2.95 * len(rows)
    f = Figure(figsize=(14.4, height), dpi=120, facecolor="white")
    canvas = FigureCanvasAgg(f)
    ink, note, clay, teal = figure.INK, figure.NOTE, figure.CLAY, figure.TEAL

    def caption(x, y, text, size=10.5, bold=False, color=ink, align="left"):
        f.text(
            x,
            1 - y / height,
            text,
            size=size,
            weight="bold" if bold else "normal",
            color=color,
            ha=align,
            parse_math=False,
        )

    caption(0.044, 0.47, "A drifting control can hide a missed recovery", 21, True)
    caption(
        0.044,
        0.80,
        f"{tag.capitalize()}  /  {rows[0]['target'].replace('_', ' ')}      •      "
        "Training events where only the control-subtracted response recovered "
        "under the earlier equations.",
        11,
        color=note,
    )
    styles = [
        {
            "color": ink,
            "linewidth": 1,
            "marker": "o",
            "markersize": 3,
            "markeredgecolor": "white",
            "markeredgewidth": 0.2,
        },
        {"color": clay, "linewidth": 1.9, "linestyle": "--"},
        {"color": teal, "linewidth": 1.9},
    ]
    f.legend(
        [Line2D([], [], **s) for s in styles],
        ["Observed", "Refitted", "Revised"],
        loc="upper right",
        bbox_to_anchor=(0.97, 1 - 0.11 / height),
        frameon=False,
        ncol=3,
        fontsize=11,
        labelcolor=ink,
    )
    positions = [0.061, 0.383, 0.705]
    for p, title in zip(
        positions,
        (
            "Fitted and observed levels",
            "Change from just before the step",
            "Change minus control change",
        ),
        strict=True,
    ):
        caption(p, 1.28, title, 12, True)
    for i, r in enumerate(rows):
        y = 1.56 + 2.95 * i
        t = r["time"]
        curves = r["lines"]
        caption(
            0.061,
            y,
            f"{r['on']}   /   {r['source'].replace('_', ' ')}  {r['step']:+g}"
            f"      •      {r['off']} held constant",
            10,
            color=note,
        )
        lo = min(v[c].min() for v in curves for c in (1, 2))
        hi = max(v[c].max() for v in curves for c in (1, 2))
        for j, pos in enumerate(positions):
            ax = f.add_axes([pos, 1 - (y + 2.05) / height, 0.263, 1.90 / height])
            ax.axvspan(t[0], r["move"], color="#eef2f4", zorder=0)
            ax.axvline(r["move"], ls=":", lw=0.8, color=note)
            if j:
                ax.axhline(0, color="#a5b9bc", lw=0.8)
                ax.set_ylim(lo - 0.09 * (hi - lo), hi + 0.10 * (hi - lo))
            ax.grid(axis="y", lw=0.6, color="#dbe2e6")
            ax.spines[:].set_visible(False)
            for k in (0, 1, 2):
                ax.plot(t, curves[k][j], markevery=max(len(t) // 28, 1), **styles[k])
            ax.margins(x=0.01, y=0.07)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(axis="both", labelsize=9, colors=note, length=0, pad=4)
            if j:
                caption(
                    pos,
                    y + 2.49,
                    f"Refit endpoint   {endpoint(curves[1][j][-1])}",
                    10,
                    True,
                    clay,
                )
                caption(
                    pos + 0.259,
                    y + 2.49,
                    f"Revised   {endpoint(curves[2][j][-1])}",
                    10,
                    True,
                    teal,
                    "right",
                )
    caption(
        0.044,
        height - 0.20,
        "Time in task units. Shading ends at the new input level. "
        "Columns two and three use identical vertical scales within each row.",
        10,
        color=note,
    )
    buf = io.BytesIO()
    canvas.print_png(buf, metadata={"Software": "Autoformalism"})
    return buf.getvalue()


def endpoint(value: float) -> str:
    return "≈ 0" if round(float(value), 5) == 0 else f"{value:+.5f}"


def run(path: Path, digest: str, folder: Path):
    verify_package.verify(path, digest)
    content = verify_package.payload(path, digest)
    marker = '<script type="application/json" id="data">'
    data = json.loads(
        content["REPORT.html"].decode().split(marker)[1].split("</script>", 1)[0]
    )
    count = 0
    for system in data["systems"]:
        groups = {}
        for row in examples(system):
            groups.setdefault((row["source"], row["target"]), []).append(row)
        for rows in groups.values():
            for i in range(0, len(rows), 2):
                count += 1
                report.save(
                    folder / f"recovery-{count}.png",
                    draw(system["system"], rows[i : i + 2]),
                )
    return count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("digest")
    cli.add_argument("folder", type=Path)
    print(run(**vars(cli.parse_args())))
