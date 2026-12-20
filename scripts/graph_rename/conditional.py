"""Test the conditional family on all earlier changed-notation omissions."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import score
from scripts.graph_choice import conditional
from scripts.graph_extrapolation.train import execute
from scripts.graph_panel.panel import valid
from scripts.graph_release import locks, release

from . import fit, omissions


def train(tag: str, root: Path, source: Path, data: dict):
    d = conditional.review(root, source)
    if d["prior"] != data["choice"]:
        raise ValueError("Changed fitting decision")
    print(tag, d["reason"], flush=True)
    return tag, d["artifact_sha256"]


def issue(folder, earlier, path, spec, data, digest):
    _, batch, info = fit.public(path)
    events = {
        r["trajectory_id"]: inputs(r)
        for r in batch
        if r["trajectory_id"] in spec["omit"]
    }
    if sorted(events) != sorted(spec["omit"]) or info["names"] != data["mapping"]:
        raise ValueError("Changed design")
    issued = conditional.predict(folder, earlier, list(events.values()))
    if issued["conditional_choice"] != digest or issued["choice"] != data["choice"]:
        raise ValueError("Different conditional decision")
    return sealed_write(
        folder / "issued.json",
        {
            "model": digest,
            "design": content_hash(events),
            "events": dict(zip(events, issued["forecasts"], strict=True)),
        },
    )["artifact_sha256"]


def evaluate(folder, path, spec, mapping, digest):
    saved = sealed_read(folder / "issued.json")
    _, training = parents.complement(path, spec)
    scales = score._scales(training)
    events = saved["events"]
    if saved["artifact_sha256"] != digest or sorted(events) != sorted(spec["omit"]):
        raise ValueError("Changed prediction")
    output = {}
    for r in release.packet(path)[1]:
        k = r["trajectory_id"]
        if k not in events:
            continue
        row = events[k]
        previous = "before_conditioning" if "conditional" in row else "selected"
        output[k] = {
            "status": row.get("conditional", {}).get("status", "unchanged"),
            "before": omissions.measured(r, row, scales, previous, mapping),
            "after": omissions.measured(r, row, scales, "selected", mapping),
        }
    if output.keys() != events.keys():
        raise ValueError("Incomplete scoring")
    return output


def run(root: Path, source: Path, paths: list[Path], workers=1):
    valid(root, [source, *paths])
    specs = parents.manifest(paths)
    prior = sealed_read(source / "models.json")
    original = sealed_read(source / "plan.json")
    if prior["plan"] != original["artifact_sha256"] or original["config"] != specs:
        raise ValueError("Changed split")
    jobs = {}
    for i, p in enumerate(sorted(paths)):
        for k, s in sorted(specs[p.name].items()):
            if s["omit"]:
                tag = p.name + "/" + k
                rel = Path(f"task-{i:03d}") / k
                data = prior["models"][tag]
                if data["original"] != s["public"]:
                    raise ValueError("Changed task")
                jobs[tag] = (root / rel, source / rel, p, s, data)
    if jobs.keys() != prior["models"].keys():
        raise ValueError("Changed training inventory")
    with _lock(root):
        code = {
            "training": conditional.identity(),
            "evaluation": omissions.identity(),
            "run": content_hash(Path(__file__).read_text()),
        }
        stamp = locks.pin(root, {"source": prior["artifact_sha256"]}, code)
        digests = execute(
            train, [(t, x[0], x[1], x[-1]) for t, x in jobs.items()], workers
        )
        decisions = sealed_write(
            root / "models.json", {"plan": stamp, "models": digests}
        )
        refs = {t: issue(*x, digests[t]) for t, x in jobs.items()}
        curves = sealed_write(
            root / "curves.json",
            {"models": decisions["artifact_sha256"], "records": refs},
        )
        results = {
            t: evaluate(f, p, s, d["mapping"], refs[t])
            for t, (f, _, p, s, d) in jobs.items()
        }
        if (
            parents.manifest(paths) != specs
            or sealed_read(source / "models.json") != prior
        ):
            raise ValueError("Inputs changed")
        return sealed_write(
            root / "scores.json",
            {"forecasts": curves["artifact_sha256"], "cases": results},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--workers", default=1, type=int)
    p.add_argument("paths", type=Path, nargs="+")
    print(run(**vars(p.parse_args()))["artifact_sha256"])
