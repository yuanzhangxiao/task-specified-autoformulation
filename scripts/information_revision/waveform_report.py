"""Plot every previously indistinguishable training response at locked parameters."""

from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import inputs
from scripts.robust_transfer.surgery import Seed
from scripts.scratch_transfer import registry

from . import resolution

ARMS = ("reference", "joint", "joint_fine")


def _delta(t, point):
    seed = Seed.parent(point)
    x = resolution.values(t, seed, point["result"].get("factor", 1))
    return x * t.data.mesh.weight[:, None]


def pairs(t, points, focus):
    """Reproduce each signed difference on the original knots in pooled SD."""
    keys = t.brief.keys
    mesh = t.data.mesh
    a = t.data.reference * mesh.weight[:, None]
    matrices = {"observed": a, **{k: _delta(t, v) for k, v in points.items()}}
    offsets = np.r_[0, mesh.batch.sizes.cumsum()]
    results = []
    for row in focus["pairs"]:
        name = row["output"]
        y = tuple(t.brief.y).index(name)
        i, j = row["left"], row["right"]
        size = row["stop"] - 1
        time = t.rows[i]["time"][: size + 1]

        def take(values, event, y=y, size=size):
            k = offsets[event]
            return values[y, k : k + size]

        curves = {
            k: np.r_[0.0, take(values, i) - take(values, j)].tolist()
            for k, values in matrices.items()
        }
        observed = np.array(curves["observed"][1:])
        for k in ARMS:
            e = np.asarray(curves[k][1:]) - observed
            if k == "joint_fine" and not np.isclose(
                float(np.sqrt(np.mean(e**2))), row["rmse_sd"], rtol=1e-10
            ):
                raise ArithmeticError(
                    "Training contrast differs from the selected evidence"
                )
        errors = {
            k: float(np.mean((np.array(curves[k][1:]) - observed) ** 2)) for k in ARMS
        }
        results.append(
            {
                "output": keys[name],
                "source": [keys[u] for u in row["sources"]],
                "left": i,
                "right": j,
                "time": time,
                "curves": curves,
                "evidence": row,
                "benefit": errors["reference"] - errors["joint_fine"],
            }
        )
    return results


def collect(public, root, pin):
    """Take all reference contradictions. Pool only bit-identical waveforms."""
    lock = p.load(root / "training/lock.json", pin)
    cases = registry.cases(public, lock["manifest"])
    records = defaultdict(list)
    panel = {}
    for job, registered in sorted(lock["jobs"].items()):
        system, rep = job.split("/")
        home = root / "jobs" / job
        item = p.load(home / "case.json", registered["decision"])
        if item["models"]["reference"]["evidence"] != "review_structure":
            continue
        if item["inputs"] != registry.packet_identity(public, cases[system]):
            raise ValueError("Changed public packet")
        t = inputs.load(*registry.public_paths(public, cases[system])).data
        points = {
            k: p.load(home / "models" / (k + ".json"), item["models"][k]["model"])[
                "selected"
            ]
            for k in ARMS
        }
        from scripts.integration_audit.training import edges

        from .checks import contrast
        from .evidence import Evidence

        ev = Evidence(t)
        target = ev.missing(edges(points["reference"]["model"]))
        focus = contrast(ev, points["joint_fine"], target)
        if not focus:
            raise ValueError("No response")
        data = {
            "id": system,
            "pairs": pairs(t, points, focus),
            "factor": item["models"]["joint_fine"]["factor"],
            "recovered": focus["energy_recovered"],
        }
        key = p.digest(data)
        panel[key] = data
        records[key].append(rep)
    return [data | {"repetitions": records[k]} for k, data in panel.items()]


def _extremes(items):
    """Prefer the larger signal on a tie. Do not hide individual adverse changes."""
    if not items:
        raise ValueError("No comparisons")
    return [
        min(items, key=lambda v: (sign * v["benefit"], -abs(v["evidence"]["peak"])))
        for sign in (-1, 1)
    ]


def _page(group, short, first=0):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    if short:
        cols = 2
        rows = len(group)
        title = "Input responses before and after repair"
        sub = "Largest and smallest gains in each system by response MSE"
        cells = [(s, d) for s in group for d in _extremes(s["pairs"])]
    else:
        item = group[0]
        cols = 3
        cells = [(item, q) for q in item["pairs"][first : first + 9]]
        rows = (len(cells) + cols - 1) // cols
        title = f"{item['id']}   /   All blocked training contrasts"
        sub = (
            f"Pairs {first + 1} to {first + len(cells)} of {len(item['pairs'])}"
            f"   •   Repetitions {', '.join(item['repetitions'])}"
        )
    width = 10.8 if short else 12.5
    height = rows * 2.18 + 2.55
    fig = plt.figure(figsize=(width, height))
    green, blue, ink, muted = "#047b65", "#c95321", "#152e46", "#4f6073"
    left = 0.082
    fig.text(left, 1 - 0.39 / height, title, fontsize=19, fontweight="bold", color=ink)
    fig.text(left, 1 - 0.72 / height, sub, fontsize=11, color=muted)
    marks = [
        ("Observed", ink, "-", 2.5),
        ("Original", muted, ":", 2.4),
        ("Joint repair", green, "--", 2.1),
        ("Finer replay when different", blue, "-.", 2.1),
    ]
    fig.legend(
        handles=[Line2D([], [], lw=w, ls=s, color=c, label=k) for k, c, s, w in marks],
        loc="upper left",
        bbox_to_anchor=(left - 0.007, 1 - 0.82 / height),
        ncol=4,
        frameon=False,
        fontsize=10,
        handlelength=3.1,
        columnspacing=1.5,
    )
    grid = fig.add_gridspec(
        rows,
        cols,
        left=left,
        right=0.968,
        bottom=0.96 / height,
        top=1 - 1.78 / height,
        wspace=0.22,
        hspace=0.55,
    )
    for i, (item, v) in enumerate(cells):
        ax = fig.add_subplot(grid[i // cols, i % cols])
        t = v["time"]
        lines = v["curves"]
        for k, (_, c, ls, w) in zip(("observed", *ARMS), marks, strict=True):
            if k == "joint_fine" and lines[k] == lines["joint"]:
                continue
            ax.plot(t, lines[k], color=c, linestyle=ls, lw=w, alpha=0.96)
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#bccad3")
        ax.grid(axis="y", color="#dce3e8", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9, pad=4, length=0, labelcolor=muted)
        ax.set_xlim(t[0], t[-1])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(y=0.12)
        label = f"{item['id']}    ·    " if short else ""
        label += f"{v['output']}    {v['left']} - {v['right']}"
        ax.set_title(
            label, loc="left", fontsize=10, color=ink, pad=9, fontweight="bold"
        )
        ax.set_title(
            f"Δ {(-v['benefit']):+.3g}" if v["benefit"] != 0 else "Δ 0",
            loc="right",
            fontsize=10,
            color=muted,
            pad=9,
        )
    fig.text(
        0.017,
        0.5,
        "Response difference  /  training SD",
        color=muted,
        rotation="vertical",
        va="center",
        fontsize=10,
    )
    fig.text(
        left,
        0.45 / height,
        "Time in supplied units. Each pair uses its common intervention window. "
        "Labels use zero-based event positions.",
        color=muted,
        fontsize=9,
    )
    fig.text(
        left,
        0.22 / height,
        "Δ = finer-policy minus original mean squared contrast error (SD²). Negative "
        "is better. Coincident curves overlap.",
        color=muted,
        fontsize=9,
    )
    return fig


def charts(data):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    if not data:
        raise ValueError("No reference contradictions")
    out, preview = io.BytesIO(), io.BytesIO()
    with PdfPages(out, metadata={"CreationDate": None, "ModDate": None}) as book:
        for j in range(0, len(data), 3):
            fig = _page(data[j : j + 3], True)
            book.savefig(fig)
            if not j:
                fig.savefig(preview, format="png", dpi=140)
            plt.close(fig)
        for item in data:
            for j in range(0, len(item["pairs"]), 9):
                fig = _page([item], False, j)
                book.savefig(fig)
                plt.close(fig)
    return {"contrasts.pdf": out.getvalue(), "extremes.png": preview.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "root", "pin", "dest"):
        parser.add_argument(
            "--" + name, required=True, type=str if name == "pin" else Path
        )
    args = parser.parse_args()
    data = collect(args.public, args.root, args.pin)
    pin = p.save(
        args.dest / "evidence.json",
        {"training": args.pin, "program": ids.sha(Path(__file__)), "systems": data},
    )
    artifacts = {}
    for name, body in charts(data).items():
        target = args.dest / name
        if not target.exists():
            with target.open("xb") as f:
                f.write(body)
        if target.read_bytes() != body:
            raise ValueError("Different figure")
        artifacts[name] = ids.sha(target)
    print(p.save(args.dest / "manifest.json", {"evidence": pin, "files": artifacts}))


if __name__ == "__main__":
    main()
