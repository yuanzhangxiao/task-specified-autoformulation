"""Merge verified publication receipts. No model-selection interface."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_ablations import verify_export
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.official_test import check_packet, study
from scripts.ordered_assessment import verify
from scripts.orion_grouped.cold import separate

TEST = "766aeb33b27afd5e21a4a43cbfc3cac1ed1a77e6c1faf1e9307d731d8168d221"
ASSESSMENT = "738468b9b069de4d3f00c8a09122fec6f8a85a2a016a119fd905e547240b9934"
BASELINE = "983c4c4784093b79da460855023f3fc3f52df661"
DEVICE = "f37cb407e2fadbdd5072c4ea39f517bf1f7175fd98f558280829d6bc2853a1c0"


def rows(archive: ZipFile, key: str) -> list[dict]:
    return list(csv.DictReader(archive.read(key + ".csv").decode().splitlines()))


def development_plans() -> dict:
    """Inspect the historical plans as data. Never check out or execute old code."""

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(ids.PROJECT), *args], text=True
        )

    plans = {}
    for path in git(
        "ls-tree", "-r", "--name-only", BASELINE, "--", "configs"
    ).splitlines():
        if (
            path.startswith("configs/phase_c_")
            and path.endswith(".json")
            and "smoke" not in path
            and "pilot" not in path
        ):
            p = json.loads(git("show", BASELINE + ":" + path))
            if (
                "cells" in p
                and p.get("status", "").startswith("frozen_")
                and p.get("development_only") is True
                and p.get("test_data_opened") is False
            ):
                plans[path] = {
                    c["benchmark_id"]: c["public_prompt_sha256"] for c in p["cells"]
                }
    if not plans:
        raise ValueError("No historical plans")
    return plans


def coverage(variants, documents, plans) -> dict:
    """Exact public-document overlap, then an optimistic panel-level comparison."""
    if {r["variant"] for r in variants} != documents.keys() or len(variants) != len(
        documents
    ):
        raise ValueError("Expected complete distinct roster")
    exact = {
        k: sorted(p for p, x in plans.items() if x.get(k) == v)
        for k, v in documents.items()
    }
    panels = {r["panel"] for r in variants if exact[r["variant"]]}
    outside = [r for r in variants if r["panel"] not in panels]
    total = sum(float(r["test_nmse"]) for r in variants)
    return {
        "commit": BASELINE,
        "plans": len(plans),
        "matches": exact,
        "documents": documents,
        "matched": sum(map(bool, exact.values())),
        "panels": sorted(panels),
        "outside": len(outside),
        "outside_share": sum(float(r["test_nmse"]) for r in outside) / total
        if total
        else None,
    }


def blind_counts(records: list[dict], mode: str) -> dict:
    """Recount exclusions rather than interpreting the returned set as a label."""
    matrix = [[0] * 3 for _ in range(3)]
    for r in records:
        if r["label"] not in {"N", "C", "H"} or r[mode] not in {"0", "1", "2"}:
            raise ValueError("Invalid behavior or decision")
        matrix["NCH".index(r["label"])][int(r[mode])] += 1
    n, c, h = matrix
    return {
        "matrix": matrix,
        "effects": sum(c[1:] + h[1:]),
        "memory": h[2],
        "false_ban": sum(n[1:]),
        "truth_lost": sum(n[1:]) + c[2],
        "one_left": sum(r[2] for r in matrix),
    }


def _assessment(path: Path) -> dict:
    receipt = verify.verify(path)
    with ZipFile(path) as z:
        rep = json.loads(z.read("evidence/summary.json"))
        cases = rows(z, "evidence/first")
    stats = rep["blind"]["overall"]
    counts = {
        k: blind_counts(cases, k)
        for k in ["energy", "ordinary", "ordered", "posterior"]
    }
    for k, v in counts.items():
        ref = stats["primary"] if k == "ordered" else stats["controls"][k]["outcome"]
        if ref["matrix"] != v["matrix"]:
            raise ValueError("Blind audit disagrees")
    return {
        "check": receipt,
        "design": rep["design"]["presentations"],
        "blocks": len({r["block"] for r in cases}),
        "blind": counts,
        "exchange": {
            k: v["primary"]["false"] for k, v in rep["exchange"]["assumption"].items()
        },
    }


def _controls(path: Path, pins: dict) -> dict:
    checks = verify_export.verify(path, pins)
    with ZipFile(path) as z:
        costs = json.loads(z.read("analysis.json"))["construction"]
        scores = {r["policy"]: r for r in rows(z, "summary") if r["split"] == "val"}
        details = {
            (r["policy"], r["presentation"]): float(r["mean"])
            for r in rows(z, "presentations")
            if r["split"] == "val"
        }
    gains = Counter()
    for (policy, name), ref in details.items():
        if policy != "refit":
            continue
        other = details["equations", name]
        tie = abs(ref - other) <= max(0.0001, 0.05 * min(ref, other))
        gains["tie" if tie else ("improved" if other < ref else "worsened")] += 1
    return {
        "check": checks,
        "construction": {k: v for k, v in costs.items() if k != "tasks"},
        "validation": scores,
        "material": dict(gains),
        "gain": 1 - float(scores["equations"]["nmse"]) / float(scores["refit"]["nmse"]),
    }


def _forecast(path: Path, method: Path) -> dict:
    rec = check_packet.check_file(path)
    with ZipFile(path) as z:
        roster = rows(z, "variants")
        tests = rows(z, "events")
        counts = json.loads(z.read("counts.json"))
        summaries = {
            k: json.loads(z.read(k + ".json"))
            for k in ("training", "validation", "test")
        }
    manifest = ids.read(method, study.results()["method"])
    docs = {k: v["document"] for k, v in manifest["tasks"].items()}
    cross = coverage(roster, docs, development_plans())
    # Each event has the same weight in the official test. Keep every loss.
    if set(Counter(r["variant"] for r in tests).values()) != {6}:
        raise ValueError("Unequal test event counts")
    loss = [float(r["event_nmse"]) for r in tests]
    share = sum(sorted(loss)[-4:]) / sum(loss)
    if abs(share - counts["largest_four_share"]) > 1e-12:
        raise ValueError("Different tail share")
    return {
        "check": rec,
        "counts": counts,
        "variants": roster,
        "overlap": cross,
        "means": {k: v["mean"] for k, v in summaries.items()},
        "primary": summaries["test"]["sources"],
        "conclusions": summaries["test"]["specifications"],
        "paths": summaries["test"]["paths"],
        "tails": {str(x): sum(a > x for a in loss) for x in (0.01, 0.1, 1.0)},
    }


def device_inputs(folder: Path) -> tuple[dict, dict, list]:
    rec = ids.read(folder / "device.json", DEVICE)
    sections = {}
    for split, sha in rec["cases"].items():
        path = folder / (split + ".json")
        if ids.sha(path) != sha:
            raise ValueError("Unrecognized device archive")
        sections[split] = sealed_read(path)["value"]
    matches = sections.pop("matches")["rows"]
    return (
        rec,
        {k: r for block in sections.values() for k, r in block["events"].items()},
        matches,
    )


def _device(folder: Path) -> dict:
    info, events, matched = device_inputs(folder)
    summary = {
        k: {
            s: v
            for s, v in r.items()
            if s
            not in (
                "time",
                "input",
                "measured",
                "forecast",
                "other_forecast",
                "auxiliaries",
                "hidden",
            )
        }
        for k, r in events.items()
    }
    peak = info["readout"]["center"] + abs(info["readout"]["gain"])
    return {
        **info,
        "events": summary,
        "training_above": sum(
            v["max_drive"] > peak for k, v in summary.items() if k.startswith("train_")
        ),
        "matches": len(matched),
        "largest_training_bound": max(
            r["endpoint_bound"] for r in matched if r["query"].startswith("train_")
        ),
        "matched_chirp": [r for r in matched if r["query"] == "test_unseen_chirp"],
    }


def collect(
    test: Path, ablation: Path, assessment: Path, method: Path, device: Path, out: Path
) -> dict:
    separate(out, [test, ablation, assessment, device, method])
    pins = json.loads(verify_export.PINS.read_bytes())
    paths = {"test": test, "ablation": ablation, "assessment": assessment}
    digests = {k: ids.sha(p) for k, p in paths.items()}
    if digests != {"test": TEST, "ablation": pins["archive"], "assessment": ASSESSMENT}:
        raise ValueError("Expected the published archives")
    with _lock(out):
        seal = ids.write(
            out / "plan.json",
            {
                "script": ids.sha(Path(__file__)),
                "packets": digests,
                "method": study.results()["method"],
                "device": DEVICE,
                "historical_plans": BASELINE,
                "post_score": True,
            },
        )[ids.DIGEST]
        jobs = {
            "forecast": lambda: _forecast(test, method),
            "controls": lambda: _controls(ablation, pins),
            "assessment": lambda: _assessment(assessment),
            "device": lambda: _device(device),
        }
        records = {key: locks.stage(out, key, seal, run) for key, run in jobs.items()}
        val = records["forecast"]["means"]["validation"]
        if float(records["controls"]["validation"]["frozen"]["nmse"]) != val:
            raise ValueError("Primary validation differs between studies")
        sample = records["forecast"]["variants"]
        if (
            abs(
                fmean(float(r["test_nmse"]) for r in sample)
                - records["forecast"]["means"]["test"]
            )
            > 1e-14
        ):
            raise ValueError("Reconstructed test average differs")
        return ids.write(out / "paper.json", {"plan": seal, **records})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("test", "ablation", "assessment", "method", "device", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    print(collect(**vars(ap.parse_args()))[ids.DIGEST])


if __name__ == "__main__":
    main()
