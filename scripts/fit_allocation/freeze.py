"""Run one blinded batch or seal all its predictions before scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import train

from . import handoff, issue, standalone, study

METHOD = "b956f2477ad17420b63be176905209b11ce8f56a"


def paths(root: Path, label: str) -> tuple[Path, Path]:
    if label not in study.enrollment(root):
        raise ValueError("Unknown experiment")
    return root / label, root / "comparisons" / label


def run(root: Path, label: str, pin: str, workers=1, redo=False) -> dict:
    """Resume at the last verified sensor. Never request the withheld responses."""
    data, dest = paths(root, label)
    folder = root / "calibration"
    request = ids.read(data / "verified.json", pin)
    design = study.enrollment(root)[label]
    if design != request["design"]:
        raise ValueError("Wrong panel")
    baseline = train.run(
        data,
        design,
        request["states"]["pin"],
        request["forms"]["pin"],
        workers,
        redo=redo,
    )
    paid = study.run(data, dest, design, baseline, folder, workers, redo)
    forecast = issue.run(data, dest, paid)
    independent = standalone.run(data, dest, folder, paid, workers, redo)
    stopping = handoff.run(data, dest, folder, paid, workers, redo)
    issue.verify(data, dest, forecast)
    return ids.write(
        dest / "lock.json",
        {
            "method": METHOD,
            "label": label,
            "verified": pin,
            "design": design,
            "reference": baseline,
            "allocation": paid,
            "issued": forecast,
            "standalone": independent,
            "stopping": stopping,
        },
    )


def collect(root: Path, batches: dict[str, str]) -> dict:
    """Bind every registered batch, including both sets of trial controls."""
    registered = study.enrollment(root)
    ids.exact(batches, set(registered))
    locked = {}
    for label, expected in registered.items():
        data, dest = paths(root, label)
        row = ids.read(dest / "lock.json", batches[label])
        if (
            row["method"] != METHOD
            or row["label"] != label
            or row["design"] != expected
        ):
            raise ValueError("Changed experiment")
        info = ids.read(data / "verified.json", row["verified"])
        reference = ids.read(data / "decisions.json", row["reference"])
        for phase in ("states", "forms"):
            if reference[phase] != info[phase]["pin"]:
                raise ValueError("Mismatched proposal history")
        index, book = study.checked(data, dest, row["allocation"])
        if index["reference"] != row["reference"]:
            raise ValueError("Different reference")
        forecasts = issue.verify(data, dest, row["issued"])
        controls = [
            ids.read(dest / f"{k}.json", row[k]) for k in ("standalone", "stopping")
        ]
        for test in (forecasts, *controls):
            if test["allocation"] != row["allocation"]:
                raise ValueError("Different allocation")
            ids.exact(test["cases"], set(book["cases"]))
        for key in book["cases"]:
            ids.read(dest / "standalone" / f"{key}.json", controls[0]["cases"][key])
            switch = controls[1]["cases"][key]
            ids.read(dest / "stopping" / f"{key}.json", switch["selection"])
            file = dest / "stopping" / f"{key}.npz"
            if file.is_symlink() or ids.sha(file) != switch["forecasts"]:
                raise ValueError("Different stopping forecast")
        locked[label] = row
    return ids.write(root / "trial-lock.json", {"panels": locked})


def verify(root: Path, pin: str) -> dict:
    """Check the externally committed combined pin before allowing any scoring."""
    record = ids.read(root / "trial-lock.json", pin)
    receipts = {label: v[ids.DIGEST] for label, v in record["panels"].items()}
    if record != collect(root, receipts):
        raise ValueError("Different experiments")
    return record["panels"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    mode = cli.add_subparsers(dest="action", required=True)
    batch = mode.add_parser("batch")
    batch.add_argument("label")
    batch.add_argument("pin")
    batch.add_argument("--workers", type=int, default=1)
    batch.add_argument("--redo", action="store_true")
    seal = mode.add_parser("seal")
    seal.add_argument("--panel", nargs=2, action="append", required=True)
    a = cli.parse_args()
    if a.action == "batch":
        result = run(a.root, a.label, a.pin, a.workers, a.redo)
    else:
        if len(dict(a.panel)) != len(a.panel):
            cli.error("Duplicate panel")
        result = collect(a.root, dict(a.panel))
    print(json.dumps(result, indent=2))
