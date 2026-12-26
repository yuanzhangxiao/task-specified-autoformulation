"""Recompute training and validation NMSEs offline with Python 3.10+.

Run this trusted script with the ZIP path and the independently supplied
SHA-256 as arguments. No extraction, browser, solver or model code is used.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import stat
from hashlib import sha256
from pathlib import Path
from statistics import fmean, pstdev
from zipfile import ZipFile

LIMIT = 32 * 1024**2
NAMES = {
    "README.txt",
    "REPORT.html",
    "evidence.json",
    "choices.csv",
    "events.csv",
    "requirements.csv",
    "interpretation.csv",
    "verify_package.py",
    "SHA256SUMS",
}


def payload(path: Path, digest: str) -> dict[str, bytes]:
    """Authenticate first. Only read the finite list of flat files."""
    with path.open("rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT or sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected archive size or checksum")
    with ZipFile(io.BytesIO(raw)) as archive:
        names = set(archive.namelist())
        files = archive.infolist()
        if (
            names - {"comparison.png"} != NAMES
            or len(names) != len(files)
            or any(not stat.S_ISREG(entry.external_attr >> 16) for entry in files)
            or sum(f.file_size for f in files) > LIMIT
        ):
            raise ValueError("Unexpected archive contents")
        content = {f.filename: archive.read(f) for f in files}
    lines = content.pop("SHA256SUMS").decode().splitlines()
    if lines != [f"{sha256(b).hexdigest()}  {n}" for n, b in sorted(content.items())]:
        raise ValueError("Report files differ from the manifest")
    return content


def close(actual: float, expected: float, *, training=False) -> None:
    """Allow roundoff from physical coordinate rescaling in training fits."""
    if not math.isfinite(actual) or not math.isclose(
        actual, expected, rel_tol=1e-8 if training else 2e-12, abs_tol=1e-26
    ):
        raise ValueError(f"Score or scale mismatch {actual} vs {expected}")


def index(rows, *fields):
    out = {}
    for row in rows:
        tag = tuple(row[k] for k in fields)
        if tag in out:
            raise ValueError("Repeated identifier")
        out[tag] = row
    return out


def errors(event: dict, key: str, scale: dict) -> dict[str, float]:
    """Post-start means per target, divided by training population variance."""
    truth = event["measurements"]
    model = event["models"][key]
    n = len(event["clock"])
    if (
        not truth
        or truth.keys() != model.keys()
        or truth.keys() != scale.keys()
        or n < 2
    ):
        raise ValueError("Missing observation or output")
    result = {}
    for t, sd in scale.items():
        y, hat = truth[t], model[t]
        if not (len(y) == len(hat) == n and y[0] == hat[0] and sd > 0):
            raise ValueError("Inconsistent length, start or variation")
        result[t] = fmean((y[i] - hat[i]) ** 2 for i in range(1, n)) / sd**2
    return result


def replay(system: dict, choices: dict, outputs: dict) -> int:
    """Account for each policy exactly once on each event and each target."""
    name = system["system"]
    scale = system["settings"]["sd"]
    training = system["training"]
    validation = system["validation"]
    trials = system["trials"]
    if (
        not training
        or not validation
        or not trials
        or set(system["targets"]) != scale.keys()
        or any(v["models"].keys() != trials.keys() for v in training + validation)
    ):
        raise ValueError("Missing trajectories")
    index(training + validation, "name")
    for key, sd in scale.items():
        close(pstdev(x for e in training for x in e["measurements"][key]), sd)
    for key, v in trials.items():
        fit = fmean(fmean(errors(e, key, scale).values()) for e in training)
        close(fit, v["loss"], training=True)
    events = index(system["events"], "policy", "event")
    for policy, entry in system["table"].items():
        key = entry["key"]
        choice = choices.pop((name, policy))
        if (
            choice["slot"] != key
            or choice["id"] != trials[key]["label"]
            or choice["automatic"] != entry["grade"]
            or choice["independent_equation_review"] != trials[key]["review"]["verdict"]
        ):
            raise ValueError("Changed equation or status")
        close(entry["loss"], trials[key]["loss"], training=True)
        close(entry["loss"], float(choice["training_nmse"]))
        scores = []
        for event in validation:
            tag = event["name"]
            row = events.pop((policy, tag))
            if (
                row["system"] != name
                or row["model"] != key
                or row["served"] != key
                or row["fallback"]
                or row["per_output"].keys() != scale.keys()
            ):
                raise ValueError("Unmatched primary or fallback")
            per = errors(event, key, scale)
            scores.append(fmean(per.values()))
            close(scores[-1], row["validation_nmse"])
            for target, value in per.items():
                item = outputs.pop((name, policy, tag, target))
                if (
                    item["model"] != key
                    or item["served"] != key
                    or item["slot"] != row["slot"]
                    or item["fallback"] != "False"
                ):
                    raise ValueError("Wrong model in event table")
                close(value, float(item["output_nmse"]))
                close(value, row["per_output"][target])
                close(scores[-1], float(item["validation_nmse"]))
        close(fmean(scores), entry["validation"])
        close(fmean(scores), float(choice["validation_nmse"]))
    if events:
        raise ValueError("Unmatched event")
    return len(system["events"])


def verify(path: Path, digest: str) -> dict:
    """Use the observations in the browser view, without executing any JavaScript."""
    files = payload(path, digest)
    marker = '<script type="application/json" id="data">'
    page = files["REPORT.html"].decode()
    if page.count(marker) != 1:
        raise ValueError("No unique data block")
    data = json.loads(page.split(marker)[1].split("</script>", 1)[0])
    systems = data["systems"]
    index(systems, "system")
    compact = [
        {
            k: v
            for k, v in s.items()
            if k not in ("events", "training", "validation", "summary_votes")
        }
        for s in systems
    ]
    if data | {"systems": compact} != json.loads(files["evidence.json"]):
        raise ValueError("Report differs from evidence")
    choices = index(
        csv.DictReader(io.StringIO(files["choices.csv"].decode())), "system", "choice"
    )
    outputs = index(
        csv.DictReader(io.StringIO(files["events.csv"].decode())),
        "system",
        "policy",
        "event",
        "output",
    )
    count = sum(replay(s, choices, outputs) for s in systems)
    if choices or outputs or count != data["score_count"]:
        raise ValueError("Extra table entries or inconsistent event count")
    n = sum(len(s["validation"]) for s in systems)
    result = {}
    for label, rec in data["policies"].items():
        rows = [s["table"][label + "/primary"] for s in systems]
        if (
            len(rows) != rec["systems"]
            or n != rec["events"]
            or rec["fallbacks"]
            or sum(row["supported"] for row in rows) != rec["support"]
        ):
            raise ValueError("Mismatched denominator or support")
        close(fmean(q["loss"] for q in rows), rec["loss"], training=True)
        result[label] = fmean(q["validation"] for q in rows)
        close(result[label], rec["validation"])
    return {
        "systems": len(systems),
        "training_curves": sum(len(s["training"]) * len(s["trials"]) for s in systems),
        "validation_events": n,
        "validation_curves": sum(
            len(s["validation"]) * len(s["trials"]) for s in systems
        ),
        "policy_event_scores": count,
        "mean_validation_nmse": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("sha256")
    a = cli.parse_args()
    print(json.dumps(verify(a.archive, a.sha256), indent=2))
