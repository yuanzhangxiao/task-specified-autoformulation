"""Compare absolute trajectories and their differences for any scored exact pair."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

INK = "#15364a"
HOLD = "#b74617"
ALL = "#007462"


def extract(panel: Path, scores: Path, public: Path, driver: str, control: str) -> dict:
    """Require a single comparison with unchanged other supplied histories."""
    result = sealed_read(scores / "responses.json")
    lock = sealed_read(panel / "locked.json")
    if result["forecasts"] != lock["artifact_sha256"]:
        raise ValueError("Different forecast panel")
    (key,) = [
        k
        for k, case in result["cases"].items()
        if case["packet"] == public.name
        and case["driver"] == driver
        and case["controls"].get(control) == []
        and case["status"] == "ready"
    ]
    saved = sealed_read(panel / key / "predictions.json")
    if (
        saved["artifact_sha256"] != lock["results"][key]
        or saved["case"] != result["cases"][key]
    ):
        raise ValueError("Different forecasts")
    prompt, rows = release.packet(public)
    if content_hash([prompt, rows]) != result["public"][public.name]:
        raise ValueError("Different public training packet")
    event = saved["case"]["event"]
    selected = [
        r
        for r in result["rows"]
        if (r["packet"], r["driver"], r["control"], r["event"])
        == (public.name, driver, control, event)
    ]
    data = {r["trajectory_id"]: r for r in rows}
    title = {
        "event": event,
        "control": control,
        "n": len(rows),
        "retained": len(saved["case"]["retain"]),
    }
    curves = {}
    for target, y in sorted(data[event]["targets"].items()):
        item = {"observed": y}
        for mode in ("omitted", "included"):
            (r,) = [s for s in selected if s["arm"] == mode and s["target"] == target]
            if r["comparison"] != "same_model" or r["curves"]["observed"] != [
                float(a) - float(b)
                for a, b in zip(y, data[control]["targets"][target], strict=True)
            ]:
                raise ValueError("Incompatible measurements or forecasts")
            e = saved[mode]["forecasts"][0]
            item[mode] = e["attempts"][r["method"]]["predicted"][target]
            item[mode + "_response"] = r["curves"]["predicted"]
            item["contrast"] = r["curves"]["observed"]
            title[mode] = r["event_nmse"]
        curves[target] = item
    return title | {"curves": curves, "time": data[event]["time"]}


def draw(data: dict, caption: str, labels: dict, axis: str) -> bytes:
    """Use the same two fitted models for the levels and contrast of each target."""
    n = len(data["curves"])
    height = 2.2 + n * 2.65
    colors = [INK, HOLD, ALL]
    styles = ["-", "--", "-."]
    fig = Figure(figsize=(12.8, height), dpi=128, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.42 / height, caption, fontsize=19, weight="bold", color=INK)
    desc = (
        f"Observed   ·   {data['event']} vs {data['control']}",
        f"Both omitted   ·   {data['retained']} fitting events",
        f"Both included   ·   {data['n']} fitting events",
    )
    fig.legend(
        [
            Line2D([0], [0], color=c, ls=s, lw=2.3)
            for c, s in zip(colors, styles, strict=True)
        ],
        desc,
        loc="upper left",
        bbox_to_anchor=(0.032, 1 - 0.51 / height),
        ncols=3,
        fontsize=10.5,
        labelcolor=INK,
        frameon=False,
        handlelength=3,
    )
    fig.text(
        0.04,
        1 - 1.19 / height,
        "Intervention trajectory",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.537,
        1 - 1.19 / height,
        "Difference from its control",
        fontsize=13,
        weight="bold",
        color=INK,
    )
    axes = fig.subplots(n, 2, squeeze=False, sharex=True)
    fig.subplots_adjust(
        left=0.09,
        right=0.974,
        bottom=1.05 / height,
        top=1 - 1.47 / height,
        wspace=0.25,
        hspace=0.35,
    )
    for i, (key, row) in enumerate(data["curves"].items()):
        for j, fields in enumerate(
            [
                ("observed", "omitted", "included"),
                ("contrast", "omitted_response", "included_response"),
            ]
        ):
            ax = axes[i][j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dfe5e8", lw=0.65)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#d4e1e7")
            ax.tick_params(colors=INK, labelsize=9, length=0, pad=5)
            ax.set_ylabel(labels.get(key, key), color=INK, fontsize=10.5)
            ax.margins(x=0.01, y=0.10)
            for field, color, style in zip(fields, colors, styles, strict=True):
                ax.plot(data["time"], row[field], c=color, ls=style, lw=2)
            if i == n - 1:
                ax.set_xlabel(axis, color=INK, fontsize=10)
    omission = data["omitted"]
    loss = f"{omission:.4f}" if omission is not None else "undefined"
    fig.text(
        0.04,
        0.18 / height,
        f"With both events omitted, the intervention forecast has NMSE {loss}.  "
        "Including the pair gives an in-sample comparison.",
        fontsize=10.5,
        color=INK,
    )
    png = BytesIO()
    canvas.print_png(png)
    return png.getvalue()


def render(out: Path, data: dict, caption: str, labels: dict, axis: str) -> Path:
    """Freeze the display configuration separately from numerical decisions."""
    with _lock(out), rc_context({"text.parse_math": False, "text.usetex": False}):
        plan = locks.pin(
            out,
            {
                "data": content_hash(data),
                "caption": caption,
                "labels": labels,
                "axis": axis,
            },
            {"plot": content_hash(Path(__file__).read_text())},
        )
        png = draw(data, caption, labels, axis)
        path = out / "levels-and-differences.png"
        if path.is_symlink() or (path.exists() and path.read_bytes() != png):
            raise ValueError("Figure changed")
        if not path.exists():
            path.write_bytes(png)
        sealed_write(
            out / "manifest.json", {"plan": plan, "figure": content_hash(png.hex())}
        )
        return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("panel", "scores", "public", "out"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--driver", required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--caption", default="Forecasts and paired responses")
    p.add_argument("--label", action="append", default=[])
    p.add_argument("--axis", default="Time")
    args = p.parse_args()
    config = dict(s.split("=", 1) for s in args.label)
    subset = extract(args.panel, args.scores, args.public, args.driver, args.control)
    print(render(args.out, subset, args.caption, config, args.axis))
