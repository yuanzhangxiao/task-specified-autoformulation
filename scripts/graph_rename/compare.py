"""Read the full training fits only after locking the alternative notation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.score import _scales
from scripts.graph_choice import policy
from scripts.graph_extrapolation.train import execute
from scripts.graph_release import locks, release

from . import fit

ARMS = ("prior", "panel", "challenger", "selected")


def compare(first, second, mapping, sd):
    """Compare predictions in the original physical units and fitting SDs."""
    changes = {}
    for arm in ARMS:
        old, new = first["methods"][arm], second["methods"][arm]
        a = first["attempts"][old]["predicted"]
        b = second["attempts"][new]["predicted"]
        if a.keys() != sd.keys() or set(b) != {mapping[k] for k in sd}:
            raise ValueError("Different target keys")
        gaps = {}
        for name, scale in sd.items():
            x, y = a[name], b[mapping[name]]
            if len(x) < 2 or len(y) != len(x) or not math.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid scope or scale")
            if not all(map(math.isfinite, [*x, *y])):
                raise ValueError("Nonfinite prediction")
            gaps[name] = max(abs(s - t) / scale for s, t in zip(x, y, strict=True))
        changes[arm] = {
            "original": old,
            "changed": new,
            "max_sd": max(gaps.values()),
            "per_target": gaps,
        }
    return changes


def one(root, public, previous, item, receipts):
    name = public.name
    key = name + "/full"
    text, rows = release.packet(public)
    rows.sort(key=lambda r: r["trajectory_id"])
    folder = root / item["tag"]
    _, masked, info = fit.public(public)
    if (
        info != {k: item[k] for k in info}
        or content_hash([text, rows]) != info["original"]
    ):
        raise ValueError("Different fitting record")
    bundle = policy.restore(folder / "selection", folder / "panel", folder / "compact")
    if bundle[-1]["public"] != item["copy"]:
        raise ValueError("Unmatched exposed training batch")
    earlier = sealed_read(previous / "issued" / key / "curves.json")
    original = sealed_read(previous / key / "choice.json")
    if (
        receipts[key] != content_hash([earlier["plan"], earlier["value"]])
        or original["public"] != item["original"]
        or not original["training_only"]
    ):
        raise ValueError("Control data changed")
    old = earlier["value"]
    mapped = {e["trajectory_id"]: inputs(e) for e in masked}
    reference = {e["trajectory_id"]: inputs(e) for e in rows}
    if old.keys() != reference.keys() or old.keys() != mapped.keys():
        raise ValueError("Lost or added events")
    issued = {k: policy.one(bundle, d) for k, d in mapped.items()}
    scale = _scales(rows)
    delta = {}
    for k, r in old.items():
        if r["design"] != content_hash(reference[k]) or issued[k][
            "design"
        ] != content_hash(mapped[k]):
            raise ValueError("Control requests changed")
        delta[k] = compare(r, issued[k], info["names"], scale)
    summary = {}
    for arm in ARMS:
        summary[arm] = {
            "same_method": sum(
                q[arm]["original"] == q[arm]["changed"] for q in delta.values()
            ),
            "max_sd": max(q[arm]["max_sd"] for q in delta.values()),
        }
    return name, {
        "predictions": content_hash(issued),
        "components": summary,
        "events": delta,
    }


def run(root, previous, paths, out, workers):
    """Require all fits before inspecting any comparison or making a figure."""
    if any(
        out.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(out.resolve())
        for p in (*paths, root, previous)
    ):
        raise ValueError("Use a separate comparison destination")
    with _lock(out):
        plan, tasks = fit.plan(root, paths)
        frozen = fit.check(root, tasks, plan)
        control = sealed_read(previous / "issued/forecasts.json")
        config = {
            "models": frozen["artifact_sha256"],
            "control": control["artifact_sha256"],
        }
        pin = locks.pin(
            out,
            config,
            {
                "compare": content_hash(Path(__file__).read_text()),
                "choice": policy.identity(),
            },
        )
        jobs = [(root, p, previous, tasks[p.name], control["records"]) for p in paths]
        results = execute(one, jobs, workers)
        if (plan, tasks) != fit.plan(root, paths) or frozen != fit.check(
            root, tasks, plan
        ):
            raise ValueError("Changed experiments")
        return sealed_write(out / "comparison.json", {"plan": pin, "records": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "previous", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
