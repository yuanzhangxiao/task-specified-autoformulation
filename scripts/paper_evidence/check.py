"""Independent arithmetic checks for the paper materials. Python 3.11+ only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, pstdev
from zipfile import ZipFile

PAPER = "19b04dcdcb7c399c74916bc2b4e91fbf46620569135be737b9c67a7afe09dffa"


def _ok(test, reason):
    if not test:
        raise ValueError(reason)


def _same(a, b):
    _ok(math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), f"Values differ: {a} and {b}")


def sealed(raw, external=None):
    data = json.loads(raw)
    sig = data.pop("artifact_sha256")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    _ok(sig == digest and (external is None or external == sig), "Record changed")
    return data


def _recount(traces, report, waves):
    """Rebuild the device metrics from outputs alone, without latent derivatives."""
    groups = defaultdict(list)
    for r in traces:
        groups[r["protocol"]].append(r)
    ref = report["device"]
    _ok(groups.keys() == ref["events"].keys(), "Event roster differs")
    scale = pstdev(
        float(r["observed"]) for r in traces if r["protocol"].startswith("train_")
    )
    _same(scale, ref["scale"])

    def values(name, key):
        return [float(r[key]) for r in groups[name]]

    for key, event in ref["events"].items():
        y = values(key, "observed")
        for col, nmse in [("easy", "other_nmse"), ("hard", "nmse")]:
            x = values(key, col)
            losses = [((a - b) / scale) ** 2 for a, b in zip(x[1:], y[1:], strict=True)]
            _same(fmean(losses), event[nmse])
            if col == "hard":
                _same(
                    sum(losses[-len(losses) // 3 :]) / sum(losses), event["last_share"]
                )
    a = values("train_initial_output_a", "observed")
    b = values("train_initial_output_b", "observed")
    t = values("train_initial_output_a", "time")
    rate = ref["readout"]["decay"]
    discrepancy = max(
        abs(x - y - (a[0] - b[0]) * math.exp(-rate * s))
        for x, y, s in zip(a, b, t, strict=True)
    )
    _ok(discrepancy < 1.4e-8, "Training decay check failed")
    cycle = ref["events"]["test_fast_frequency"]["cycles"]
    p, q, r = values("test_fast_frequency", "observed")[-101::50]
    _ok(q > p and r < q, "No cycle reversal")
    limit = abs(ref["readout"]["gain"]) * math.hypot(*ref["readout"]["slopes"])
    cap = limit * cycle["max_state_distance"] * cycle["period"]
    bound = min((q - r - cap) / 2, (2 * q - r - p - cap) / 4)
    _same(bound, cycle["minimum_max_error_bound"])
    _ok(len(waves) == len(groups) * 12, "Window count differs")

    def contribution(key, start, end, weights):
        times = values(key, "time")
        x = values(key, "observed")
        i = times.index(float(start))
        j = times.index(float(end))
        return (x[j] - x[i] * float(weights["retention"])) / float(weights["weight"])

    for w in waves:
        slow = contribution(w["match"], w["match_start"], w["match_end"], w)
        candidate = contribution(w["query"], w["start"], w["end"], w)
        _same(abs(slow - candidate), float(w["drive_gap"]))
        allowed = limit * float(w["weighted_distance"])
        _same(allowed, float(w["drive_gap_limit"]))
        den = 2 * (1 + float(w["retention"]))
        _same(
            max(0, abs(slow - candidate) - allowed) * float(w["weight"]) / den,
            float(w["endpoint_bound"]),
        )
    return {
        "events": len(groups),
        "windows": len(waves),
        "cycle_lower_bound": bound,
        "decay_replay_max_error": discrepancy,
    }


def check(archive):
    """Use no external files or packages, and extract nothing."""
    with ZipFile(archive) as z:
        items = z.namelist()
        _ok(
            len(items) == len(set(items)) and all(Path(n).name == n for n in items),
            "Need distinct flat files",
        )
        meta = sealed(z.read("sources.json"))
        _ok(
            set(meta["files"]) | {"sources.json", "BRIEF.pdf"} == set(items),
            "Wrong members",
        )
        for name, digest in meta["files"].items():
            _ok(
                hashlib.sha256(z.read(name)).hexdigest() == digest,
                f"Changed file {name}",
            )
        _ok(z.read("BRIEF.pdf").startswith(b"%PDF"), "Not a PDF")
        report = sealed(z.read("paper.json"), PAPER)

        def rows(name):
            return list(csv.DictReader(z.read(name + ".csv").decode().splitlines()))

        scores = rows("official-events")
        loss = [float(r["event_nmse"]) for r in scores]
        forecast = report["forecast"]
        _ok(
            len(loss) == 168 and all(x["fallback"] == "False" for x in scores),
            "Missing request or changed forecast status",
        )
        _same(fmean(loss), forecast["means"]["test"])
        _same(median(loss), forecast["check"]["median"])
        _same(
            sum(sorted(loss)[-4:]) / sum(loss), forecast["counts"]["largest_four_share"]
        )
        known = rows("coverage")
        _same(
            sum(float(x["test_nmse"]) for x in known if x["panel_in_plans"] == "0")
            / sum(float(x["test_nmse"]) for x in known),
            forecast["overlap"]["outside_share"],
        )
        pre = [x for x in rows("validation-prefit") if x["applicable"] == "True"]
        saved = sum(int(x["late_fits"]) - int(x["early_fits"]) for x in pre)
        _ok(saved == 130, "Prefit audit differs")
        val = {
            x["policy"]: float(x["nmse"])
            for x in rows("validation-summary")
            if x["split"] == "val"
        }
        gain = 1 - val["equations"] / val["refit"]
        _same(gain, report["controls"]["gain"])
        _same(val["frozen"], forecast["means"]["validation"])
        for row in rows("blind"):
            n, c, h = json.loads(row["matrix"])
            _ok(
                sum(n) == sum(c) == sum(h) == 48
                and int(row["truth_lost"]) == sum(n[1:]) + c[2]
                and int(row["effects"]) == sum(c[1:] + h[1:])
                and int(row["memory"]) == h[2],
                "Blind counts disagree",
            )
        return {
            "test_events": len(loss),
            "mean_nmse": fmean(loss),
            "saved_fits": saved,
            "relative_validation_gain": gain,
            "device": _recount(rows("device-traces"), report, rows("matched-windows")),
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    print(json.dumps(check(ap.parse_args().archive), indent=2))
