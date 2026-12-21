"""Classify the synthetic laws with no access to training losses or forecasts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import breadth, catalogue, family_space, membership, panel, study


def design(seed: int) -> dict:
    """Freeze the registered panel, ordered slots, operator library and probes."""
    packet = study.positive.make("linear")["case"]
    names = packet["contract"]["external_inputs"]
    slots = {
        name: {"center": 0.0, "scale": 1.0, "text": f"tanh(({name}-(0.0))/(1.0))"}
        for name in names
    }
    modules = [
        Path(__file__),
        *(Path(m.__file__) for m in (breadth, catalogue, family_space, membership)),
    ]
    return {
        "upstream": study.identity(),
        "code": {path.name: content_hash(path.read_text()) for path in modules},
        "mpmath": version("mpmath"),
        "seed": seed,
        "slots": slots,
        "laws": [asdict(law) for law in panel.draw()],
        "synthetic_only": True,
        "scoring_inputs": False,
    }


def certify(folder: Path, workers: int, seed: int) -> dict:
    """Save separate block and full-catalogue proofs, resuming completed laws."""
    cfg = design(seed)
    slots = cfg["slots"]
    with _lock(folder):
        pin = sealed_write(folder / "plan.json", cfg)["artifact_sha256"]
        laws = panel.draw()
        checks = family_space.enumerate_blocks(slots)
        blocks = locks.stage(
            folder,
            "blocks",
            pin,
            partial(family_space.check_blocks, checks, laws, seed),
        )
        terms = catalogue.catalogue(slots)
        complete = locks.stage(
            folder,
            "catalogue",
            pin,
            partial(catalogue.check, folder, pin, terms, laws, workers, seed),
        )
        if design(seed) != cfg:
            raise ValueError("Changed coverage inputs during evaluation")
        return sealed_write(
            folder / "summary.json",
            {
                "plan": pin,
                "blocks": content_hash(blocks),
                "catalogue": content_hash(complete),
            },
        )


def load(folder: Path) -> tuple[dict, dict, dict]:
    """Read only certificates from a complete and unchanged audit."""
    cfg = sealed_read(folder / "plan.json")
    saved = sealed_read(folder / "summary.json")
    pin = cfg["artifact_sha256"]
    if saved["plan"] != pin or design(cfg["seed"]) != {
        k: v for k, v in cfg.items() if k != "artifact_sha256"
    }:
        raise ValueError("Changed coverage design")
    values = []
    for name in ("blocks", "catalogue"):
        record = sealed_read(folder / f"{name}.json")
        if record["plan"] != pin or content_hash(record["value"]) != saved[name]:
            raise ValueError("Wrong coverage proof")
        values.append(record["value"])
    return cfg, *values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=membership.SEED)
    args = parser.parse_args()
    result = certify(args.folder, args.workers, args.seed)
    _, checks, full = load(args.folder)
    for name in family_space.BUDGETS:
        ids = {
            int(i) + 1
            for b in checks["blocks"]
            if name in b["budgets"]
            for i in b["included"]
        }
        print(name, sorted(ids))
    print("full", len(full["included"]), "in", len(full["excluded"]), "out")
    print(result["artifact_sha256"])
