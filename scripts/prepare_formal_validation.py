"""Custodian for the validation split of an independently pinned public release.

The numerical worker receives only the method and public/requests.json. This
command has no split option and never enumerates hidden or diagnostic files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.benchmarks.phase_c_release import load_public_cell
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.schemas.public_fitting import PublicSplit
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import freeze, requests
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.orion_grouped import cold

FILES = ("specification.json", "proposer_prompt.txt", "train.json", "val.json")


def _roster(root: Path, expected: str, method: dict) -> list[dict]:
    """Authenticate the full release's roster before reading any observation."""
    path = root / "summary.json"
    if path.is_symlink() or (root / "public").is_symlink():
        raise ValueError("Linked release")
    packet = read_json(path)
    ids.exact(packet, {"value", "sha256"})
    data = packet["value"]
    if packet["sha256"] != expected or content_sha256(data) != expected:
        raise ValueError("Wrong release commitment")
    names = sorted(method["tasks"])
    if (
        not names
        or data["status"] != "complete"
        or data["ready_for_development"] is not True
        or data["whole_phase_c_roster_ready"] is not True
        or data["expected_cells"] != len(names)
        or data["ready_cells"] != len(names)
        or data["test_generated"] is not False
        or sorted(c["cell"] for c in data["cells"]) != names
        or not all(c["ready_for_development"] is True for c in data["cells"])
    ):
        raise ValueError("Expected the complete registered development roster")
    return data["cells"]


def _convert(split: PublicSplit) -> list[dict]:
    """Map the public field names to the frozen schedule schema."""
    out = []
    for item in split.rows:
        row = item.model_dump(mode="json")
        row["inputs"] = row.pop("external_inputs")
        row["covariates"] = row.pop("fixed_covariates")
        out.append(row)
    return out


def _read(root: Path, cell: dict, item: dict) -> list[dict]:
    name = cell["cell"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Invalid public directory name")
    folder = root / "public" / name
    if folder.is_symlink():
        raise ValueError("Linked public packet")

    def verify() -> None:
        for key in FILES:
            if ids.sha(folder / key) != cell["files"][f"public/{name}/{key}"]:
                raise ValueError(f"Changed public file in {name}: {key}")

    verify()
    if ids.sha(folder / "proposer_prompt.txt") != item["document"]:
        raise ValueError("Task differs from the frozen reading")
    _, training, validation = load_public_cell(folder)
    verify()
    train = sorted(_convert(training), key=lambda r: r["trajectory_id"])
    if content_hash(train) != item["training"]:
        raise ValueError("Training data differ from the frozen task")
    rows = _convert(validation)
    if {r["trajectory_id"] for r in train} & {r["trajectory_id"] for r in rows}:
        raise ValueError("Shared event identifiers across splits")
    return rows


def prepare(
    method_dir: Path, expected: str, root: Path, release_id: str, out: Path
) -> dict:
    """Preserve recorded event order. Write the two sealed partitions separately."""
    cold.separate(out, [root, method_dir])
    method = freeze.load(method_dir, expected)
    cells = _roster(root, release_id, method)
    with _lock(out):
        plan = ids.write(
            out / "plan.json",
            {
                "method": expected,
                "release": release_id,
                "split": "val",
                "custodian": ids.sha(Path(__file__)),
            },
        )
        panels = {c["cell"]: _read(root, c, method["tasks"][c["cell"]]) for c in cells}
        public, answers = requests.separate(method, "val", panels)
        key_dir = out / "private"
        if key_dir.is_symlink():
            raise ValueError("Linked answer directory")
        key_dir.mkdir(mode=0o700, exist_ok=True)
        answer = ids.write(key_dir / "outcomes.json", answers)
        req = ids.write(out / "public/requests.json", public)
        return ids.write(
            out / "commitments.json",
            {
                "plan": plan[ids.DIGEST],
                "method": expected,
                "release": release_id,
                "split": "val",
                "request": req[ids.DIGEST],
                "outcomes": answer[ids.DIGEST],
                "variants": len(panels),
                "events": sum(map(len, panels.values())),
            },
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("method", "release", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--expect-method", required=True)
    cli.add_argument("--expect-release", required=True)
    args = cli.parse_args()
    receipt = prepare(
        args.method, args.expect_method, args.release, args.expect_release, args.out
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
