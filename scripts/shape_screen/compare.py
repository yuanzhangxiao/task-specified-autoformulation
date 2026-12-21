"""Plot training responses for paired edits and corresponding single edits."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import parents, search
from scripts.graph_release import locks

from . import assemble, diagnose, protected, review, safeguards, tandem


def forecast(box, name, edits, n, expected):
    """Reconstruct a verified trial and independently replay the complete events."""
    spec = box["spec"]
    for edit in edits:
        spec, key = search.append(spec, name, edit["new_term"])
        if key != edit["coefficient"]:
            raise ValueError("Coefficient mismatch")
        spec["formula"]["parameters"][key] = edit["value"]
    e = parents.engine(box, spec, n)
    records = e.model.run(e.records, e.vector(spec["formula"]["parameters"]))
    out = {}
    scale = np.array([diagnose._scales(box["rows"])[k] for k in e.names])
    for row, (y, _) in zip(e.rows, records, strict=True):
        observed = diagnose.arrays([row.targets], e.names)[0]
        out[row.trajectory_id] = {
            "pred": dict(zip(e.names, y.tolist(), strict=True)),
            "loss": diagnose._mse([y.T], [observed], scale),
        }
    if not np.isclose(
        np.mean([r["loss"] for r in out.values()]), expected, rtol=1e-5, atol=1e-11
    ):
        raise ValueError("Independent evaluation disagrees with the original trial")
    return out


def summarize(box, pair, models):
    x, y, k = pair["on"], pair["off"], pair["target"]
    events = {row["trajectory_id"]: row for row in box["rows"]}
    obs = np.subtract(events[x]["targets"][k], events[y]["targets"][k])
    idx = pair["start"]
    j = idx + int(np.argmax(abs(obs[idx:])))
    if events[x]["time"][j] != pair["peak_time"] or obs[j] != pair["observed"]:
        raise ValueError("Inconsistent protected comparison")
    out = {}
    for tag, data in models.items():
        contrast = np.subtract(data[x]["pred"][k], data[y]["pred"][k])
        loss = [data[v]["loss"] for v in events]
        old = [models["Parent"][v]["loss"] for v in events]
        out[tag] = {
            "peak": float(contrast[j]),
            "rmse": float(np.sqrt(np.mean((contrast[idx:] - obs[idx:]) ** 2))),
            "nmse": float(np.mean(loss)),
            "gain": np.subtract(old, loss).tolist(),
            "contrast": contrast.tolist(),
        }
    return {
        "pair": pair,
        "time": events[x]["time"],
        "events": list(events),
        "observed": obs.tolist(),
        "models": out,
    }


def chart(data, path):
    """Use aligned time axes and bars centered on zero for event tradeoffs."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure

    palette = ["#8b4e79", "#c95f24", "#007868"]
    ink = "#16334a"
    pair = data["pair"]
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#ccd5d6",
            "xtick.color": ink,
            "ytick.color": ink,
            "text.usetex": False,
            "text.parse_math": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    ):
        fig = Figure(figsize=(12, 7.4), dpi=140, facecolor="#fbfbf7")
        fig.text(
            0.078,
            0.93,
            f"Protecting the response in {pair['target']}",
            size=21,
            weight="bold",
        )
        fig.text(
            0.078,
            0.887,
            f"{pair['on']} minus {pair['off']}     /     {pair['driver']}     /     "
            "Training events only",
            size=11,
        )
        a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.28, 1]})
        fig.subplots_adjust(
            left=0.078, right=0.966, top=0.78, bottom=0.205, wspace=0.25
        )
        t = np.array(data["time"])
        a.set_title(
            "Difference between trajectories", loc="left", weight="bold", pad=15
        )
        a.plot(t, data["observed"], color=ink, lw=1.8, label="Observed")
        a.axvline(pair["peak_time"], color="#b9c4c4", ls=":", zorder=0)
        a.set_xlabel("Time in supplied units")
        a.set_ylabel(f"Difference in {pair['target']}")
        b.set_title("Decrease in training NMSE", loc="left", weight="bold", pad=15)
        b.axvline(0, color=ink, lw=0.65)
        b.set_yticks(np.arange(len(data["events"])), data["events"], fontsize=8.3)
        b.invert_yaxis()
        b.set_xlabel("Lower error to the right    (units of 0.001)")
        for ax in (a, b):
            ax.grid(axis="y" if ax is a else "x", color="#dfe6e2", lw=0.6)
            ax.set_axisbelow(True)
        for i, (label, record) in enumerate(data["models"].items()):
            a.plot(
                t,
                record["contrast"],
                color=palette[i],
                lw=[3.4, 1.7, 1.7][i],
                ls=["-", (0, (4, 2)), (0, (2.5, 2.5))][i],
                label=label,
            )
            if i:
                b.barh(
                    np.arange(len(data["events"])) + (i - 1.5) * 0.33,
                    np.asarray(record["gain"]) * 1000,
                    height=0.315,
                    color=palette[i],
                )
        a.legend(ncol=2, loc="upper right", fontsize=8.7, frameon=False)
        peak = "     ·     ".join(
            f"{k}  {v['peak']:.3f}" for k, v in data["models"].items()
        )
        fig.text(
            0.078,
            0.094,
            f"At time {pair['peak_time']:g}     /     "
            f"Observed  {pair['observed']:.3f}     ·     {peak}",
            size=10.7,
            weight="bold",
        )
        fig.text(
            0.078,
            0.048,
            "The parent and paired response can overlap. Each bar compares one "
            "training event with the parent across all outputs.",
            size=9.7,
        )
        fig.savefig(path, format="png")


def build(root, public):
    two, config = review.summary(root, "tandem")
    one, earlier = review.summary(root, "protected")
    base, check = review.summary(root, "audit")
    tested, controls = review.summary(root, "locations")
    screen, choice = review.summary(root, "suite")
    archive = assemble.index(root / "source")
    if (
        config["one"] != one["artifact_sha256"]
        or earlier["proposals"]
        or check["checks"] != tested["artifact_sha256"]
        or check["proposals"]
        or earlier["screen"] != controls["screen"]
        or earlier["screen"] != screen["artifact_sha256"]
        or choice["parents"] != archive["artifact_sha256"]
        or sealed_read(root / "protected/plan.json")["code"] != protected.identity()
        or sealed_read(root / "tandem/plan.json")["code"]["driver"]
        != content_hash(Path(tandem.__file__).read_text())
    ):
        raise ValueError("Mismatched cases")
    folder = root / "comparison"
    with _lock(folder):
        pin = locks.pin(
            folder,
            {"pairs": two["artifact_sha256"], "single": base["artifact_sha256"]},
            {"driver": content_hash(Path(__file__).read_text())},
        )
        summary = []
        for name, sites in two["tasks"].items():
            ref = archive["tasks"][name]
            parent, rows, _ = assemble.load(root / "source", public, name, ref)
            prompt, _ = assemble.read_public(public / name, ref["public"])
            box = safeguards.case(parent, rows, prompt)
            inverse = {v: k for k, v in parent["equations"]["symbols"].items()}
            item = sealed_read(root / "suite" / ref["public"] / "report.json")
            if item["artifact_sha256"] != screen["tasks"][name]["digest"]:
                raise ValueError("Different training parent")
            n = 2 * item["value"]["screens"][-1]["parts"]
            original = base["tasks"][name]
            for site, tags in sites.items():
                for tag, test in tags.items():
                    comparison = original["sites"][site][
                        "simple" if tag == "starter" else "extra"
                    ]
                    if not comparison["passed"] or test["selected"] is None:
                        continue
                    previous = comparison["attempts"][-1]
                    new = test["attempts"][test["selected"]]
                    specs = {
                        "Parent": ([], original["parent"]["nmse"]),
                        "One term": ([previous["change"]], previous["loss"]),
                        "Paired terms": ([new["first"], new["change"]], new["loss"]),
                    }
                    results = {
                        k: forecast(box, inverse[site], edits, n, score)
                        for k, (edits, score) in specs.items()
                    }
                    for pair in new["protected"]:
                        case = summarize(box, pair, results)
                        label = f"case-{len(summary) + 1:02}"
                        sealed_write(
                            folder / f"{label}.json", {"plan": pin, "case": case}
                        )
                        image = folder / f"{label}.png"
                        chart(case, image)
                        summary.append(
                            {
                                "variant": name,
                                "site": site,
                                "menu": tag,
                                "file": image.name,
                                "sha256": hashlib.sha256(
                                    image.read_bytes()
                                ).hexdigest(),
                            }
                        )
        return sealed_write(folder / "summary.json", {"plan": pin, "charts": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    print(build(**vars(cli.parse_args()))["artifact_sha256"])
