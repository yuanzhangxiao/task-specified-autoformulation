"""Make a training-study model archive for one policy and independently reissue it."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.phase_c_run import portable
from scripts.protected_rehearsal import deliver, detached, joint_export, predict
from scripts.shape_screen import assemble

from . import assessment, ledger


def _materialize(directory, src, spec, selected, key):
    """Copy sealed model definitions. Only the winning revision can replace the rule."""
    tag = spec["public"]
    if not re.fullmatch("[a-f0-9]{64}", tag) or not all(
        q.isidentifier() for q in spec["order"]
    ):
        raise ValueError("Unexpected model location")
    recipe = sealed_read(src / tag / "selection.json")
    if (
        recipe.pop("artifact_sha256") != spec["selection"]
        or recipe["base"] != spec["original"]
        or recipe["implementation"] != predict.implementation()
    ):
        raise ValueError("Inconsistent base model")
    target = directory / tag
    for name in portable._names(spec):
        item = sealed_read(src / tag / "base" / name)
        item.pop("artifact_sha256")
        sealed_write(target / "base" / name, item)
    if selected:
        recipe.update(primary=selected["rule"], graph=selected["graph"], revision=key)
    model = sealed_write(target / "selection.json", recipe)
    return spec | {"selection": model["artifact_sha256"]}


def export(root: Path, public: Path, dest: Path, arm: str, workers: int = 1) -> dict:
    """Read only full-data choices. No robustness scores are needed for delivery."""
    if arm not in assessment.POLICIES or workers < 1:
        raise ValueError("Need a named policy and positive worker count")
    receipt, panel = assessment.read(dest / "fitted")
    base = ledger.openings(dest, root, receipt)["full"]
    source = root / "connected"
    original = sealed_read(source / "manifest.json")
    verified = sealed_read(source / "verified.json")
    parent = sealed_read(dest / "full" / "plan.json")["config"]["verified"]
    if (
        verified["manifest"] != original["artifact_sha256"]
        or parent != verified["artifact_sha256"]
        or verified["archive"] != detached._digest(source / "MODELS.zip")
    ):
        raise ValueError("Unverified archive")
    output = dest / "archives" / arm
    with _lock(output):
        pin = locks.pin(
            output,
            {"arm": arm, "fitted": receipt["artifact_sha256"]},
            {
                "driver": detached._digest(Path(__file__)),
                "archive": joint_export.identity(),
                "reader": detached._digest(Path(ledger.__file__)),
            },
        )
        models, jobs, expected, cases = {}, {}, {}, {}
        for name, spec in original["tasks"].items():
            tag = spec["public"]
            row = panel["full", name]
            if tag != row["public"]:
                raise ValueError("Different public packet")
            chosen, _, extra = ledger.rows(dest, "full", base, name, row)
            ident = row["arms"][arm]
            option = chosen["choices"].get(ident)
            if (option is None) != (ident == assessment.BEFORE):
                raise ValueError("Unverified policy")
            key = content_hash(
                [pin, chosen["artifact_sha256"], extra["artifact_sha256"], ident]
            )
            item = _materialize(output, source, spec, option, key)
            models[name] = item
            expected[name] = row["scores"][ident]
            _, rows = assemble.read_public(public / name, tag)
            cases[name] = rows
            jobs[name] = (
                output / "unpacked" / tag,
                item["selection"],
                [inputs(r) for r in rows],
                output / "issued" / tag,
                pin,
            )
        manifest = sealed_write(
            output / "manifest.json", {"plan": pin, "tasks": models}
        )
        path = deliver.archive(output, manifest)
        detached.unpack(path, output / "unpacked", manifest)
        issued = execute(joint_export._issue, jobs, workers)
        stats = {}
        for name, spec in models.items():
            saved = sealed_read(output / "unpacked" / spec["public"] / "selection.json")
            check = joint_export.verify(
                cases[name], issued[name], expected[name], saved["scales"]
            )
            if check["digest"] != expected[name]["digest"]:
                raise ValueError("Different event forecasts after unpacking")
            stats[name] = check
        return sealed_write(
            output / "verified.json",
            {
                "plan": pin,
                "manifest": manifest["artifact_sha256"],
                "archive": detached._digest(path),
                "tasks": stats,
                "mean": fmean(s["mean"] for s in stats.values()),
                "events": sum(s["events"] for s in stats.values()),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "public", "dest"):
        cli.add_argument("--" + argument, type=Path, required=True)
    cli.add_argument("--arm", choices=assessment.POLICIES, required=True)
    cli.add_argument("--workers", type=int, default=1)
    info = export(**vars(cli.parse_args()))
    print(info["archive"], info["events"], info["mean"])
