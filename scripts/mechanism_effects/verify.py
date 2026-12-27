"""Verify a downloaded evidence package using only Python 3.10+.

Run this trusted script with the archive path and its independently supplied
SHA-256. There is no extraction or execution of files from the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

LIMIT = 384 * 1024**2


def validate(ok, reason):
    if not ok:
        raise ValueError(reason)


def unpack(path: Path, expected: str) -> dict:
    validate(
        hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Archive digest"
    )
    with zipfile.ZipFile(path) as z:
        files = z.infolist()
        validate(
            1 < len(files) < 60
            and len(files) == len(set(z.namelist()))
            and sum(x.file_size for x in files) <= LIMIT,
            "Archive entries",
        )
        raw = {x.filename: z.read(x) for x in files}
    manifest = raw.pop("SHA256SUMS").decode().splitlines()
    actual = [f"{hashlib.sha256(v).hexdigest()}  {k}" for k, v in sorted(raw.items())]
    validate(manifest == actual, "Manifest mismatch")
    return raw


def moments(record: dict):
    """Independent exact moments for the supplied small linear problems."""
    n = len(record["b"])
    validate(
        1 <= n <= 12 and len(record["D"]) == len(record["c"]) == n, "Matrix dimensions"
    )
    z = list(map(Fraction, record["b"]))
    values = []

    def dot(a, b):
        return sum(Fraction(x) * y for x, y in zip(a, b, strict=True))

    for _ in range(2 * n):
        values.append(dot(record["c"], z))
        z = [dot(row, z) for row in record["D"]]
    return values


def control_totals(rows):
    comparisons = Counter()
    cases = set()
    for row in rows:
        case = row["input"]
        ident = case["id"]
        pred = row["estimate"]
        cert = pred["certificate"]
        actual = row["answer"]
        validate(
            ident not in cases and ident == pred["case"], "Control identity mismatch"
        )
        cases.add(ident)
        m = moments(case)
        validate(list(map(str, m)) == cert["moments"], "Incorrect kernel moment")
        j = next((i for i, v in enumerate(m) if v), None)
        first = "zero" if j is None else "negative" if m[j] < 0 else "positive"
        validate(cert["order"] == j and cert["initial"] == first, "Onset mismatch")
        for key in ("identity", "initial", "global"):
            outcome = (
                "withheld"
                if cert[key] == "unresolved"
                else ("correct" if cert[key] == actual[key] else "wrong")
            )
            comparisons[key + "_" + outcome] += 1
        comparisons["path_error"] += int(pred["graph"]["path"] != actual["identity"])
        comparisons["changed_last_sign"] += int(
            pred["graph"]["last"] != pred["transformed_graph"]["last"]
        )
        comparisons["delayed"] += int(j is not None and j > 0)
    return dict(comparisons)


def labels_checked(cases: dict, audit: dict):
    """Reconcile the separate anonymization test to the exact model roster."""
    tasks = audit["tasks"]
    validate(cases.keys() == tasks.keys(), "Renaming roster")
    totals = Counter()
    peak = 0.0
    for k, c in cases.items():
        validate(tasks[k].keys() == c["models"].keys(), "Renaming slots")
        for slot, fit in c["models"].items():
            row = tasks[k][slot]
            count = len(fit["pairs"])
            routes = sum(p["decomposition"] is not None for p in fit["pairs"])
            validate(
                row["pairs"] == count and row["routes"] == routes, "Renaming pairs"
            )
            validate(
                row["traces"] == (count if "review" in fit else 0), "Renaming traces"
            )
            validate(row["mismatches"] == 0, "Inconsistent certificates")
            gap = row["max_discrepancy"]
            validate(0 <= gap <= 1e-5, "Trace mismatch")
            peak = max(peak, gap)
            for field in ("pairs", "routes", "mismatches", "traces", "permuted"):
                totals[field] += int(row[field])
    return dict(totals) | {"max_discrepancy": peak}


def counts(data: dict):
    """Count fits, structures, effects and distinct tasks separately."""
    total = Counter()
    signals = {}
    exclusions = Counter()
    panel = Counter()
    labels = Counter()
    cross = Counter()
    groups = set()
    by_task = Counter()
    onsets = set()
    mixed_slots = set()
    active = set()
    checks = Counter()
    peaks = Counter()
    for key, case in data["cases"].items():
        total["systems"] += 1
        for slot, f in case["models"].items():
            total["fits"] += 1
            total[f["family"]] += 1
            groups.add((key, f["signature"]))
            total["source_steps"] += f["samples"]
            total["initial_unresolved_grid"] += int("grid_check" in f)
            if "grid_check" in f:
                total["extra_mesh_below_tolerance"] += int(
                    f["grid_check"][-1]["mesh"] <= 1e-5
                )
            total["split_initial_" + f["original_split"]] += 1
            if "precision_check" in f:
                total["split_recovered"] += int(f["paths"]["status"] == "computed")
                total["stable_agreement"] += int(f["precision_check"]["agrees"])
                peaks["decimal_total"] = max(
                    peaks["decimal_total"], f["paths"].get("max_sum_error", 0)
                )
                peaks["stable_components"] = max(
                    peaks["stable_components"],
                    *f["precision_check"]["errors"].values(),
                    0,
                )
            if "review" in f:
                r = f["review"]
                total["review"] += 1
                panel[r["verdict"]] += 1
                for method in ["first", "second"]:
                    check = r[method]
                    checks[method + "_" + check["outcome"]] += 1
                    if check["outcome"] == "agree":
                        peaks[method] = max(peaks[method], *check["errors"].values())
                checks["transformed"] += int(r["transformed"]["agrees"])
                peaks["transformed"] = max(
                    peaks["transformed"],
                    *r["transformed"].get("errors", {}).values(),
                    0,
                )
            if f["selected"]:
                total["selected"] += 1
                total["supported"] += int(f["old"]["supported"])
                total["represented"] += int(f["review"]["verdict"] == "represented")
            for r in f["companions"]:
                if "effect" not in r:
                    exclusions[r["scope"]] += 1
                    continue
                total["extra_questions"] += 1
                eff = r["effect"]
                labels[eff["analytic"]] += 1
                if r["kind"] == "negative_loop" and r["status"] == "consistent":
                    cross[eff["direction"]] += 1
            for p in f["pairs"]:
                total["pairs"] += 1
                m = p["measurements"]
                total["unresolved_pairs"] += int(
                    any(v["direction"] == "unresolved" for v in m.values())
                )
                for name, v in m.items():
                    signals.setdefault(name, Counter())[v["direction"]] += 1
                if "kernel" in p["certificate"]:
                    total["constant_kernel"] += 1
                    total["kernel_" + p["certificate"]["kernel"]["global"]] += 1
                if (
                    m["local"]["direction"] == "positive"
                    and m["via"]["direction"] == "mixed"
                ):
                    total["local_positive_sustained_mixed"] += 1
                    total["reverses_in_event"] += int(
                        m["via"]["event_counts"]["mixed"] > 0
                    )
                    onsets.add((key, f["signature"]))
                    mixed_slots.add((key, slot))
                    by_task[key] += 1
                if "free" in m:
                    total["input_pairs"] += 1
                    if m["via"]["direction"] in {"positive", "negative"}:
                        total["one_signed_via"] += 1
                        if m["free"]["direction"] == "mixed":
                            active.add(key)
                            total["one_signed_via_free_mixed"] += 1
                paths = p["decomposition"]
                if paths:
                    total["input_partitions"] += 1
                    peaks["cancellation"] = max(
                        peaks["cancellation"], paths.get("cancellation", 0)
                    )
    total.update(
        structures=len(groups),
        reversing_structures=len(onsets),
        reversing_fits=len(mixed_slots),
        mixed_free_systems=len(active),
    )
    return {
        "totals": dict(total),
        "discrepancies": dict(peaks),
        "review": dict(panel),
        "grid": {k: dict(v) for k, v in signals.items()},
        "control": control_totals(data["controls"]),
        "label_check": labels_checked(data["cases"], data["label_check"]),
        "confirmed": dict(checks),
        "analytic": dict(labels),
        "remaining": dict(exclusions),
        "negative_path": dict(cross),
        "reversing_tasks": dict(by_task),
    }


def validate_curves(data, series):
    """Recompute training loss in raw units and check pair identity and ranges."""
    n = 0
    validate(series.keys() == data["cases"].keys(), "Case list")
    for k, c in data["cases"].items():
        block = series[k]
        events = block["events"]
        ys = [c["names"][y] for y in c["y"]]
        reviewed = {s for s, r in c["models"].items() if "review" in r}
        validate(reviewed == block["models"].keys(), "Review list")
        for s, item in block["models"].items():
            fit = c["models"][s]
            squared = []
            for given, pred in zip(events, item["predicted"], strict=True):
                for y in ys:
                    observed = given["targets"][y]
                    n += 1
                    validate(
                        len(observed) == len(pred[y]) == len(given["time"]),
                        "Wrong grid",
                    )
                    sd = c["units"]["sd"][y]
                    squared.append(
                        statistics.fmean(
                            ((p - t) / sd) ** 2
                            for p, t in zip(pred[y][1:], observed[1:], strict=True)
                        )
                    )
            loss = statistics.fmean(squared)
            validate(
                math.isclose(loss, fit["training"], rel_tol=1e-8, abs_tol=1e-10),
                f"Training loss {s} {loss} vs {fit['training']}",
            )
            trace = item["trace"]
            validate(
                trace["sizes"] == [len(e["time"]) for e in events], "Time mismatch"
            )
            for pair, sample in zip(fit["pairs"], trace["rows"], strict=True):
                validate(
                    all(pair[key] == sample[key] for key in ["source", "target"]),
                    "Mispaired",
                )
                validate(
                    all(
                        len(v) == sum(trace["sizes"]) for v in sample["series"].values()
                    ),
                    "Sample count",
                )
                cut = set()
                start = 0
                for width in trace["sizes"]:
                    cut.add(start)
                    start += width
                stats = pair["measurements"].copy()
                if pair["decomposition"]:
                    stats.update(
                        {
                            i: pair["decomposition"]["stats"][i]
                            for i in ("bypass", "relay", "return")
                        }
                    )
                for name, x in sample["series"].items():
                    validate(all(map(math.isfinite, x)), "Nonfinite curve")
                    q = [v for i, v in enumerate(x) if i not in cut]
                    validate(
                        (min(q), max(q)) == (stats[name]["min"], stats[name]["max"]),
                        "Range mismatch",
                    )
    return n


def verify(path, expected):
    raw = unpack(path, expected)
    data = json.loads(raw["evidence.json"])
    series = json.loads(raw["curves.json"])
    summary = counts(data)
    validate(summary == json.loads(raw["summary.json"]), "Data and summary disagree")
    n = validate_curves(data, series)
    return {
        "totals": summary["totals"],
        "control": summary["control"],
        "label_check": summary["label_check"],
        "training_curves": n,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("sha256")
    args = cli.parse_args()
    print(json.dumps(verify(args.archive, args.sha256), indent=2))
