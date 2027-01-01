"""Read already scored synthetic interventions and plot every changed local forecast.

No training or re-issuance. A page is included when either joint policy changes
any served target curve. Exact repetitions share the same page. All four
commands and every target are shown even when a difference is adverse.
"""

from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import comparison as cmp
from .waveform_report import ARMS


def _source(root, system, rep, scores, truth, scales):
    """Check actual plotted values against the immutable release and target losses."""
    curves, labels = {}, {}
    grid = None
    for arm in ARMS:
        name = f"{arm}.{rep}"
        row = scores[name]
        file = root / "issued" / system / name / "forecasts.json"
        if ids.sha(file) != row["sha256"]:
            raise ValueError("Changed issued forecast")
        responses = p.load(file)["responses"]
        check = cmp.scores(responses, truth, scales)
        if check["nmse"] != row["nmse"]:
            raise ValueError("Changed aggregate error")
        curves[arm] = {}
        labels[arm] = {}
        for slot in cmp.SLOTS:
            curve = responses[slot]["forecast"]["curve"]
            event = row["events"][slot]
            if grid is None:
                grid = curve["time"]
            if (
                grid != curve["time"]
                or event["curve"] != p.digest(curve["targets"])
                or event["targets"] != check["events"][slot]["targets"]
            ):
                raise ValueError("Changed time, label or error")
            curves[arm][slot] = curve["targets"]
            labels[arm][slot] = {"errors": event["targets"], "route": event["route"]}
    return {"time": grid, "values": curves, "labels": labels}


def collect(root, metrics, pin, answer):
    """Group only identical curves with the same displayed errors and serving routes."""
    index = p.load(metrics / "result.json", pin)
    plan = p.load(metrics / "plan.json", index["plan"])
    if ids.sha(answer) != plan["answer"]:
        raise ValueError("Unreleased answers")
    frames = p.read(answer)["systems"]
    if frames.keys() != index["cases"].keys():
        raise ValueError("System mismatch")
    pages = []
    total = 0
    for system, tag in sorted(index["cases"].items()):
        row = p.load(metrics / "cases" / (system + ".json"), tag)
        if row["system"] != system or row["plan"] != index["plan"]:
            raise ValueError("Incompatible forecast scores")
        scores = row["scores"]
        truth = frames[system]["targets"]
        groups = defaultdict(list)
        data = {}
        for rep in sorted({k.split(".")[1] for k in scores}):
            total += 1
            part = _source(root, system, rep, scores, truth, row["scales"])
            if len({p.digest(q) for q in part["values"].values()}) == 1:
                continue
            key = p.digest(part)
            groups[key].append(rep)
            data[key] = part
        for key, reps in groups.items():
            pages.append(
                {
                    "system": system,
                    "repetitions": reps,
                    "reported": key,
                    "actual": truth,
                    **data[key],
                }
            )
    return total, pages


INK, MUTED, ORIGINAL, JOINT, FINER = (
    "#142f47",
    "#475e75",
    "#61778b",
    "#007c68",
    "#bf4919",
)


def page(plt, item):
    """One column per crossed input, shared ordinate within each output."""
    targets = sorted(item["actual"])
    if not targets or len(targets) > 2:
        raise ValueError("Only one or two measured targets")
    n = len(targets)
    height = 2.29 + 2.8 * n
    fig, axes = plt.subplots(n, 4, squeeze=False, sharey="row", figsize=(13.6, height))
    fig.subplots_adjust(
        left=0.073,
        right=0.981,
        bottom=0.73 / height,
        top=1 - 1.88 / height,
        wspace=0.115,
        hspace=0.69,
    )
    left = 0.073
    fig.text(
        left,
        1 - 0.37 / height,
        "Forecasts on new inputs",
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.98,
        1 - 0.35 / height,
        item["system"] + "    ·    " + ", ".join(item["repetitions"]),
        ha="right",
        fontsize=14,
        color=INK,
    )
    lines = [
        ("actual", "Observed", INK, "-", 2.7),
        ("reference", "Original", ORIGINAL, ":", 2.3),
        ("joint", "Joint repair", JOINT, "--", 2.2),
        ("joint_fine", "Finer replay if different", FINER, "-.", 2.0),
    ]
    for x, (_arm, name, color, style, width) in zip(
        [left, 0.265, 0.44, 0.66], lines, strict=True
    ):
        y = 1 - 0.72 / height
        fig.add_artist(
            plt.Line2D(
                [x, x + 0.036],
                [y, y],
                color=color,
                lw=width,
                ls=style,
                transform=fig.transFigure,
            )
        )
        fig.text(x + 0.045, y, name, va="center", color=INK, fontsize=10.6)
    fig.text(
        left,
        1 - 1.08 / height,
        "Numbers above each panel give target NMSE in legend order. "
        "A star marks a substituted forecast.",
        color=MUTED,
        fontsize=10,
    )
    for i, key in enumerate(targets):
        for j, s in enumerate(cmp.SLOTS):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.set_frame_on(False)
            ax.grid(axis="y", color="#dce6eb", lw=0.8)
            ax.tick_params(length=0, pad=5, colors=MUTED, labelsize=9)
            ax.locator_params(axis="x", nbins=5)
            ax.locator_params(axis="y", nbins=5)
            ax.margins(x=0.02, y=0.12)
            if not j:
                ax.set_ylabel(key, color=INK, fontsize=11, labelpad=11)
            ax.text(
                0.0,
                1.2,
                "Schedule " + s,
                fontsize=10,
                fontweight="bold",
                transform=ax.transAxes,
                color=INK,
            )
            ax.plot(item["time"], item["actual"][key][j], color=INK, lw=2.7)
            for k, (arm, _, color, style, width) in enumerate(lines[1:]):
                y = item["values"][arm][s][key]
                if arm == "joint_fine" and item["values"]["joint"][s][key] == y:
                    continue
                label = item["labels"][arm][s]
                value = label["errors"][key]
                text = f"{value:.3g}" + ("*" if label["route"] != "primary" else "")
                ax.plot(item["time"], y, lw=width, color=color, ls=style)
                ax.text(
                    k * 0.35,
                    1.045,
                    text,
                    fontsize=9.8,
                    color=color,
                    transform=ax.transAxes,
                )
    fig.text(
        left,
        0.17 / height,
        "Time and levels use the supplied units. "
        "Columns share a vertical scale within each row. Identical traces overlap.",
        fontsize=9.7,
        color=MUTED,
    )
    return fig


def render(pages):
    """Drop volatile metadata to make same-environment reruns byte comparable."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if not pages:
        return {}
    book, preview = io.BytesIO(), io.BytesIO()
    with (
        plt.rc_context({"text.parse_math": False, "text.usetex": False}),
        PdfPages(book, metadata={"CreationDate": None, "ModDate": None}) as pdf,
    ):
        for i, entry in enumerate(pages):
            fig = page(plt, entry)
            pdf.savefig(fig)
            if i == 0:
                fig.savefig(preview, format="png", dpi=120)
            plt.close(fig)
    return {"forecasts.pdf": book.getvalue(), "preview.png": preview.getvalue()}


def run(root, metrics, pin, answer, dest, *, verify=False):
    if dest.is_symlink() or any(
        dest.resolve().is_relative_to(q.resolve()) for q in (root, metrics)
    ):
        raise ValueError("Separate report destination required")
    total, pages = collect(root, metrics, pin, answer)
    if not verify:
        dest.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, raw in render(pages).items():
        path = dest / name
        if not verify and not path.exists():
            with path.open("xb") as s:
                s.write(raw)
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise ValueError("Different figure")
        files[name] = p.sha(path)
    return p.save(
        dest / "manifest.json",
        {
            "scores": pin,
            "program": ids.sha(Path(__file__)),
            "assignments": total,
            "pages": [
                {k: item[k] for k in ("system", "repetitions", "reported")}
                for item in pages
            ],
            "files": files,
        },
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "metrics", "pin", "answer", "dest"):
        parser.add_argument(
            "--" + name, required=True, type=str if name == "pin" else Path
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
