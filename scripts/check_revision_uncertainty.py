"""A controlled test of omitted and unresolved requirements on identical outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import transfer_panel
from autoformalism.staged_topology import content_hash
from scripts import run_revision_rehearsal as runner
from scripts import score_revision_rehearsal as score
from scripts.run_public_cstr_discovery import checkpoint


def control(*, missing: bool, drift: bool):
    """Change the available information only. No generator label reaches search."""
    c, rows = transfer_panel.train_case("linear")
    if missing:
        inputs = set(c["external_inputs"])
        removed = {
            p["requirement_id"] for p in c["required_paths"] if p["source"] in inputs
        }
        c["required_paths"] = [
            p for p in c["required_paths"] if p["requirement_id"] not in removed
        ]
        c["requirements"] = [r for r in c["requirements"] if r["id"] not in removed]
        c["required_inputs"] = []
    if drift:
        c["auxiliaries"] = ["drift"]
        c["units"]["drift"] = "dimensionless"
        for j, r in enumerate(rows):
            r["auxiliaries"]["drift"] = [(j + 1) * t / r["time"][-1] for t in r["time"]]
    return {"contract": c, "train": rows}


def run(root: Path) -> dict:
    """The same constructor, fitting budget and eligibility checks in four cells."""
    policy = {
        "runtime": _runtime(),
        "code": runner._code(),
        "control": content_hash(Path(__file__).read_text()),
        "selection": content_hash(Path(score.__file__).read_text()),
    }
    results = {}
    for missing in (False, True):
        for drift in (False, True):
            label = ("omitted" if missing else "declared") + (
                "-drift" if drift else "-isolated"
            )
            packet = control(missing=missing, drift=drift)
            c, train = packet["contract"], packet["train"]
            pin = content_hash([policy, packet])
            panel = checkpoint(
                root, label, pin, lambda packet=packet: runner._panel(packet)
            )
            roster, records = {}, {}
            for arm, entries in panel["arms"].items():
                roster[arm] = []
                for entry in entries:
                    spec = entry["spec"]
                    key = content_hash([c, spec, train])
                    roster[arm].append(key)
                    if key not in records:
                        runner._job((root, key, packet, spec, content_hash([pin, key])))
                        records[key] = runner.sealed_read(
                            root / "fits" / (key + ".json")
                        )["result"]
            results[label] = score.select(panel, roster, records, train)
    return sealed_write(root / "controls.json", {"policy": policy, "cases": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=runner.ROOT / "uncertainty")
    args = cli.parse_args()
    with _lock(args.root):
        results = run(args.root)
        for label, item in results["cases"].items():
            print(
                label,
                item["status"],
                item["open_inputs"],
                item["added_paths"],
                len(item["recommendations"]),
            )
