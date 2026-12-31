"""Pack a local, offline comparison reader. Only use already released scores."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount as old
from scripts.scratch_transfer import registry

from . import backup, statistics

TEMPLATE = Path(__file__).with_name("review.html")
SENTINEL = "@@PANEL_JSON@@"
ARM = ("routed", *backup.ARMS)


def _short(x):
    if isinstance(x, dict):
        return {k: _short(v) for k, v in x.items()}
    if isinstance(x, list):
        return list(map(_short, x))
    if isinstance(x, float):
        return float(format(x, ".10g"))
    return x


def _model(entry: dict) -> dict:
    return {
        "status": entry["boundary"]["status"],
        "floor": entry["history"]["bound"] if entry["history"] else None,
        "loss": entry["training_nmse"],
        "size": entry["size"],
        "formal": entry["supported"],
        "equations": entry["equations"],
    }


def _case(root, key, reference, scores, source, profile, batch):
    names = list(reference["targets"])
    targets = {k: v for k, v in profile["roles"].items() if v in names}
    inputs = {k: v for k, v in profile["roles"].items() if v not in names}
    if set(targets.values()) != set(names):
        raise ValueError("Unmatched targets")
    grid = batch["0"]["time"]
    records = {}
    table = {}
    values = []
    for method in ARM:
        for tag in statistics.labels(method):
            path = root / "issued" / key / tag / "forecasts.json"
            data = old._locked(path, source[key, tag]["sha256"])
            primary = (
                "routed"
                if method in ("invariant", "backup", "shield")
                else "compact"
                if method == "combined"
                else method
            )
            anchor = primary + "." + tag.split(".")[1]
            selected = profile["models"][anchor]
            if primary == method and data["model"] != selected["model"]:
                raise ValueError("Wrong display model")
            events = {}
            for slot, row in data["responses"].items():
                event = scores[tag]["events"][slot]
                reply = row["forecast"]
                if (
                    reply["selected"] != selected["primary"]
                    or reply["curve"]["time"] != grid
                    or row["design"] != ids.content_hash(batch[slot])
                    or event["fallback"] != reply["curve"]["fallback"]
                ):
                    raise ValueError("Forecast identity mismatch in reader")
                target = reply["curve"]["targets"]
                uid = ids.content_hash(target)
                if uid not in table:
                    table[uid] = len(values)
                    values.append(target)
                events[slot] = {
                    "index": table[uid],
                    "nmse": event["nmse"],
                    "targets": event["targets"],
                    "route": event["route"],
                    "issues": event["issues"],
                    "supported": event["supported"],
                    "rejected": event["rejected"],
                }
            records[tag] = {
                "primary": anchor,
                "events": events,
                "nmse": scores[tag]["nmse"],
            }
    return {
        "family": reference["family"],
        "targets": targets,
        "inputs": inputs,
        "time": grid,
        "forcing": {
            slot: q["inputs"] | q["auxiliaries"] | q["covariates"]
            for slot, q in batch.items()
        },
        "models": {k: _model(v) for k, v in profile["models"].items()},
        "units": profile["units"],
        "records": records,
        "curves": values,
        "truth": reference["targets"],
    }


def load(label, panel, root, recount, profiles):
    """No selection code or communication. Both independent inputs are pinned."""
    score = ids.read(root / "analysis/recount.json", recount)
    info = ids.read(root / "analysis/profiles.json", profiles)
    proof = ids.read(root / "analysis/training.json", score["inputs"]["assigned"])
    lock = old._locked(root / "issued/lock.json", score["inputs"]["issued"])
    public = registry.cases(panel, lock["manifest_sha256"])
    source = {(r["id"], r["arm"]): r for r in lock["records"]}
    reference = old._locked(panel / "reference.json", score["inputs"]["truth"])[
        "systems"
    ]
    if (
        info["training"] != proof["training"]
        or set(info["systems"]) != set(public)
        or set(public) != set(reference)
        or set(score["cases"]) != set(public)
    ):
        raise ValueError("Mixed panels")
    by_case = {}
    for key, item in public.items():
        batch = old._locked(panel / item["schedules"], item["sha256"]["schedules"])[
            "batch"
        ]
        by_case[key] = _case(
            root,
            key,
            reference[key],
            score["cases"][key],
            source,
            info["systems"][key],
            old._factorial(batch),
        )
    return {
        "name": label,
        "id": recount,
        "systems": by_case,
        "reps": list(registry.REPS),
        "summary": score["summary"]["methods"],
        "comparisons": {
            k: {
                metric: {n: v for n, v in c[metric].items() if n != "systems"}
                for metric in ("A", "B", "nmse")
            }
            for k, c in score["summary"]["comparisons"].items()
        },
        "costs": proof["costs"],
    }


def render(data: list) -> str:
    """Escape raw-text terminators even for untrusted channel or expression text."""
    if not data or len({d["name"] for d in data}) != len(data):
        raise ValueError("Need distinct panels")
    template = TEMPLATE.read_text()
    if template.count(SENTINEL) != 1:
        raise ValueError("Invalid template")
    content = json.dumps(
        _short(data), ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return template.replace(
        SENTINEL,
        content.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
    )


def publish(dest, text):
    data = text.encode()
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, dest)
    if dest.is_symlink() or dest.read_bytes() != data:
        raise ValueError("Use a fresh path for a different report")
    return ids.sha(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--study",
        nargs=5,
        action="append",
        required=True,
        metavar=("TITLE", "PUBLIC", "ROOT", "RECOUNT", "PROFILES"),
    )
    a = parser.parse_args()
    data = [
        load(title, Path(base), Path(root), score, profiles)
        for title, base, root, score, profiles in a.study
    ]
    print(json.dumps({"report": str(a.dest), "sha256": publish(a.dest, render(data))}))


if __name__ == "__main__":
    main()
