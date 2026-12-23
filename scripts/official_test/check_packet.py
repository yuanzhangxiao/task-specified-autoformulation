"""Recalculate the reported NMSE using Python's standard library and the CSVs."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from hashlib import sha256
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

# This refers to the official result sealed before building the presentation.
SUMMARY = "5649e4a56b6d9dba40b34845cf525e0c738ef98e3df5b1d423613213eb530562"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _same(a, b):
    require(isclose(a, float(b), rel_tol=2e-12, abs_tol=1e-22), "Numerical mismatch")


def _index(rows: list, fields: tuple) -> dict:
    index = {tuple(r[k] for k in fields): r for r in rows}
    require(len(index) == len(rows) > 0, "Duplicate or empty table")
    return index


def recalculate(variants: list, events: list, targets: list, curves) -> dict:
    """Use the time samples and scales, omitting exactly one start per target."""
    v = _index(variants, ("variant",))
    e = _index(events, ("variant", "event"))
    keys = ("variant", "event", "target")
    t = _index(targets, keys)
    series = defaultdict(list)
    for row in curves:
        key = tuple(row[k] for k in keys)
        time, y, p = (float(row[k]) for k in ("time", "observed", "predicted"))
        require(all(map(isfinite, (time, y, p))), "Nonfinite measurement or forecast")
        delta = p - y
        _same(delta, row["error"])
        prior = series[key]
        require(
            row["scored"] == str(bool(prior)) and (not prior or time > prior[-1][0]),
            "Bad time or inclusion flag",
        )
        prior.append((time, delta))
    require(
        series.keys() == t.keys()
        and {k[:2] for k in t} == e.keys()
        and {k[:1] for k in e} == v.keys(),
        "Table rosters differ",
    )
    by_event = defaultdict(list)
    by_task = defaultdict(list)
    groups = defaultdict(list)
    n = 0
    for k, points in series.items():
        sd = float(t[k]["training_sd"])
        require(
            0 < sd < float("inf")
            and len(points) - 1 == int(e[k[:2]]["scored_per_target"]) > 0,
            "Scale or length differs",
        )
        _same(points[0][1], t[k]["start_error"])
        mse = fmean(err * err for _, err in points[1:])
        n += len(points) - 1
        _same(sqrt(mse), t[k]["rmse"])
        loss = mse / (sd * sd)
        _same(loss, t[k]["nmse"])
        by_event[k[:2]].append(loss)
    for k, losses in by_event.items():
        require(
            len(losses) == int(v[k[:1]]["targets"])
            and e[k]["model"] == v[k[:1]]["model"],
            "Wrong targets or model",
        )
        _same(fmean(losses), e[k]["event_nmse"])
        by_task[k[:1]].append(fmean(losses))
    for k, values in by_task.items():
        require(len(values) == int(v[k]["events"]), "Missing event")
        _same(fmean(values), v[k]["test_nmse"])
        groups[v[k]["panel"]].append(fmean(values))
    all_events = [fmean(z) for z in by_event.values()]
    return {
        "variants": len(v),
        "panels": len(groups),
        "events": len(e),
        "histories": len(t),
        "samples": n,
        "mean": fmean(fmean(z) for z in by_task.values()),
        "panel_mean": fmean(fmean(z) for z in groups.values()),
        "event_mean": fmean(all_events),
        "median": median(all_events),
        "worst": max(all_events),
    }


def check_file(path: Path) -> dict:
    """Read in place without extracting files or running model code."""
    with ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate member")
        hashes = json.loads(z.read("checksums.json"))
        require(set(hashes) == set(z.namelist()) - {"checksums.json"}, "Wrong members")
        for name, value in hashes.items():
            require(
                sha256(z.read(name)).hexdigest() == value,
                "Checksum differs for " + name,
            )
        official = json.loads(z.read("test.json"))
        require(
            official.pop("artifact_sha256")
            == SUMMARY
            == sha256(
                json.dumps(official, sort_keys=True, allow_nan=False).encode()
            ).hexdigest(),
            "Wrong primary result",
        )

        def table(k):
            return csv.DictReader(io.StringIO(z.read(k + ".csv").decode()))

        result = recalculate(
            list(table("variants")),
            list(table("events")),
            list(table("targets")),
            table("forecasts"),
        )
    for field in ("mean", "panel_mean", "variants", "panels"):
        _same(result[field], official[field])
    for field in ("events", "median", "worst", "event_mean"):
        _same(result[field], official["event_summary"][field.removeprefix("event_")])
    require(
        result["samples"] == 73440 and result["histories"] == 240, "Wrong denominators"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(check_file(parser.parse_args().archive), indent=2))


if __name__ == "__main__":
    main()
