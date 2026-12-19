"""Optional training-only control for arbitrary event names and file order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_training
from scripts.graph_release import locks, release

from . import alternatives, api


def _text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def arrange(prompt: str, rows: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Permute independent events locally, without ever subsampling or deduplicating."""
    train = orion_training.public_rows(prompt, rows)
    ordered = []
    for row in train:
        label = row.pop("trajectory_id")
        if label in prompt:
            raise ValueError("The public task refers to a training identifier")
        given = {k: v for k, v in row.items() if k != "targets"}
        initial = {k: y[0] for k, y in row["targets"].items()}
        ordered.append((_text([given, initial]), _text(row), label))
    records = []
    restore = {}
    for i, (_, raw, source) in enumerate(sorted(ordered)):
        key = f"train_record_{i:012d}"
        if key in prompt:
            raise ValueError("A synthetic label occurs in the public task")
        records.append(json.loads(raw) | {"trajectory_id": key})
        restore[key] = source
    return records, restore


def _write(folder: Path, prompt: str, rows: list[dict]):
    if folder.is_symlink():
        raise ValueError("Unexpected directory link")
    folder.mkdir(exist_ok=True)
    content = {
        "proposer_prompt.txt": prompt,
        "train.json": _text({"name": "train", "rows": rows}),
    }
    if {p.name for p in folder.iterdir()} - content.keys():
        raise ValueError("Use a clean output directory")
    for name, text in content.items():
        file = folder / name
        if file.is_symlink() or (file.exists() and file.read_text() != text):
            raise ValueError("Inconsistent training duplicate")
        if not file.exists():
            with file.open("x") as dest:
                dest.write(text)
    if release.packet(folder) != (prompt, rows):
        raise ValueError("Training packet did not round-trip")


def fit(root: Path, public: Path) -> dict:
    """Derive a separate training input and invoke the unmodified response CLI."""
    if root.resolve().is_relative_to(
        public.resolve()
    ) or public.resolve().is_relative_to(root.resolve()):
        raise ValueError("Keep original packet and output separate")
    prompt, rows = release.packet(public)
    normalized, labels = arrange(prompt, rows)
    with _lock(root):
        source = content_hash([prompt, normalized])
        method = {
            "api": api.identity(),
            "files": {
                p.name: content_hash(p.read_text())
                for p in (Path(__file__), Path(alternatives.__file__))
            },
        }
        pin = locks.pin(
            root, {"source": content_hash([prompt, rows]), "normalized": source}, method
        )
        dst = root / "public"
        _write(dst, prompt, normalized)
        parent = api.fit(root / "study", dst)
        levels = alternatives.fit(root / "study", dst)
        if (
            parent["config"]["public"] != source
            or levels["exact"] != parent["artifact_sha256"]
        ):
            raise ValueError("Mismatched normalized fit")
        witness = parent.get("witness")
        pair = [labels[witness[k]] for k in ("on", "off")] if witness else []
        return sealed_write(
            root / "result.json",
            locks.plain(
                {
                    "plan": pin,
                    "normalized": source,
                    "labels": labels,
                    "pair": pair,
                    "primary": parent["artifact_sha256"],
                    "action": parent["action"],
                    "alternative": levels["artifact_sha256"],
                    "level_status": levels["level_status"],
                }
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    report = fit(args.root, args.public)
    print(report["action"], report["pair"], report["level_status"])
