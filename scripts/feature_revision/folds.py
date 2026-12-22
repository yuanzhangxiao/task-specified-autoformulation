"""Make isolated training complements for a fresh construction and response fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements
from scripts.cross_response import parents
from scripts.graph_release import release
from scripts.orion_grouped import cold

FOLDS = tuple(f"fold-{i}" for i in range(4))


def _install(path: Path, text: str) -> None:
    """Never overwrite an unexpected packet on resume."""
    if path.is_symlink() or path.exists():
        if path.is_symlink() or path.read_text() != text:
            raise ValueError("Different materialized training packet")
        return
    temp = path.with_suffix(".part")
    if temp.is_symlink():
        raise ValueError("Unexpected temporary link")
    temp.write_text(text)
    temp.replace(path)


def prepare(public: Path, dest: Path) -> dict:
    """Use the existing ID-only partition. No omitted labels enter a fit directory."""
    cold.separate(dest, [public])
    packets = sorted(p for p in public.iterdir() if p.is_dir())
    plan = {
        "seed": orion_complements.SEED,
        "reader": content_hash(Path(parents.__file__).read_text()),
        "tasks": parents.manifest(packets),
    }
    with _lock(dest):
        manifest = sealed_write(dest / "partition.json", plan)
        for fold in FOLDS:
            root = dest / fold / "inputs"
            for packet in packets:
                spec = plan["tasks"][packet.name][fold]
                text, rows = parents.complement(packet, spec)
                folder = root / packet.name
                if any(p.is_symlink() for p in (root.parent, root, folder)):
                    raise ValueError("Unexpected link in training copy")
                folder.mkdir(parents=True, exist_ok=True)
                _install(folder / "proposer_prompt.txt", text)
                _install(
                    folder / "train.json",
                    json.dumps({"name": "train", "rows": rows}, allow_nan=False),
                )
                if content_hash(list(release.packet(folder))) != spec["public"]:
                    raise ValueError("Different input to construction")
            if set(root.iterdir()) != {root / p.name for p in packets}:
                raise ValueError("Different packet roster")
        return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    args = cli.parse_args()
    print(prepare(args.public, args.dest)["artifact_sha256"])
