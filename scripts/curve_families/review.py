"""Read verified fits. Mask all subsequent observations for a fresh numerical audit."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as provider
from scripts.phase_c_run.sheets import cell

from . import fit, prepare, run, search


def panel(rows: list[dict]) -> str:
    """Group by exact training arrays, preserving channel roles and time order."""
    parts = {"time": [r["time"] for r in rows]}
    for role in ("inputs", "targets", "auxiliaries", "covariates"):
        parts[role] = sorted(
            content_hash([r[role][name] for r in rows]) for name in rows[0][role]
        )
    return content_hash(parts)


def replay(case: dict, spec: dict, curves: list, scores: dict) -> dict:
    """Reproduce the curves at 8 substeps, then independently refine once more."""
    y = case["target"]
    if spec["graph"] != case["spec"]["graph"]:
        raise ValueError("The graph changed")
    rows = solver._rows(case["rows"], "train")
    events = []
    signals = []
    targets = []
    for row, curve in zip(rows, curves, strict=True):
        if (
            row.trajectory_id != curve["trajectory_id"]
            or list(row.time) != curve["time"]
            or list(row.targets[y]) != curve["observed"][y]
        ):
            raise ValueError("Event misalignment")
        events.append(row.trajectory_id)
        signals.append(
            row.model_copy(
                update={"targets": {y: (row.targets[y][0],) * len(row.time)}}
            )
        )
        targets.append(np.asarray(row.targets[y]))
    sd = float(np.std(np.concatenate(targets)))
    if not sd > 0:
        raise ValueError("Constant response")

    def simulate(parts):
        model = solver._Rollout(spec["graph"], spec["formula"], [y], parts)
        point = [spec["formula"]["parameters"][k] for k in model.parameters]
        return [a[0] for a, _ in model.run([model.record(r) for r in signals], point)]

    digest = content_hash(spec)
    first = simulate(fit.RESOLUTION * 2)
    fine = simulate(fit.RESOLUTION * 4)
    if any(
        not np.array_equal(x, r["predicted"][y])
        for x, r in zip(first, curves, strict=True)
    ):
        raise ValueError("Curve differs after masking post-start observations")

    def errors(pred):
        return [
            float(np.mean(((v[1:] - w[1:]) / sd) ** 2))
            for v, w in zip(pred, targets, strict=True)
        ]

    loss = errors(first)
    if (
        not np.allclose(
            loss, [scores["events"][k] for k in events], atol=1e-12, rtol=1e-10
        )
        or abs(fmean(loss) - scores["nmse"]) > 1e-12
        or abs(max(loss) - scores["worst"]) > 1e-12
    ):
        raise ValueError("Wrong training normalization")
    gap = max(np.max(abs(x - z)) / sd for x, z in zip(first, fine, strict=True))
    return {
        "model": digest,
        "masked_replays": len(events),
        "nmse16": fmean(errors(fine)),
        "max_scaled_change": float(gap),
    }


def _arm(case: dict, row: dict) -> dict:
    ans = replay(case, row["selected"], row["curves"], row["scores"])
    visits = row["visits"]
    trials = [a for q in visits for a in q["trials"]]
    if len(trials) != row["solves"] or len(trials) > search.ROUNDS * 2:
        raise ValueError("Invalid fit count")
    calls = [a["shot"]["calls"] for a in trials if "shot" in a]
    if any(k > fit.CALLS for k in calls):
        raise ValueError("Invalid fit budget")
    visits = [
        {
            "visit": q["visit"],
            "choice": q.get("rank", {}).get("chosen"),
            "status": q["status"],
            "retained": q.get("retained"),
            "pool": q["available"],
            "extra_bindings": q["additional_bindings"],
            "outside": q.get("outside_wide_syntax", False),
            "fits": [a.get("training_nmse") for a in q["trials"]],
            "reasons": sorted(
                set(q.get("reasons", [])).union(*(t["violations"] for t in q["trials"]))
            ),
        }
        for q in row["visits"]
    ]
    return {
        **ans,
        **row["scores"],
        "visits": visits,
        "terms": row["edits"],
        "fit": row["selected"]["formula"],
        "solves": len(trials),
        "calls": sum(calls),
        "unknown_calls": len(trials) - len(calls),
        "screened": sum(q.get("rank", {}).get("screened", 0) for q in row["visits"]),
        "lines": [r["predicted"][case["target"]] for r in row["curves"]],
    }


def collect(root: Path, generated: bool = False) -> dict:
    """Never combine different training panels or relabel a dry run as 20B."""
    index = prepare.check(root)
    records = {}
    receipts = {}
    proposals = {}
    labels = {info["label"] for info in index["tasks"].values() if "label" in info}
    if not labels:
        raise ValueError("No eligible training case")
    request = provider._load(root / "20b")["requests"]
    if set(request) != labels:
        raise ValueError("Expected one prompt per training parent")
    for mode in ["controls", "generated"] if generated else ["controls"]:
        folder = root / mode
        summary = sealed_read(folder / "summary.json")
        plan = sealed_read(folder / "plan.json")
        config = plan["config"]
        if (
            summary["plan"] != plan["artifact_sha256"]
            or config["index"] != index["artifact_sha256"]
            or plan["code"] != run.identity()
            or not plan["training_only"]
            or set(summary["cases"]) != labels
            or tuple(config["policies"])
            != (search.GENERATED if mode == "generated" else search.CONTROL)
            or config["cap"] != fit.CALLS
            or config["starts"] != 2
            or config["visits"] != search.ROUNDS
        ):
            raise ValueError("Different fitting plan")
        if mode == "generated":
            proposals = run.suggestions(root, index)
            if proposals != config["proposals"]:
                raise ValueError("Unbound LLM proposals")
        receipts[mode] = summary["artifact_sha256"]
        for name, item in index["tasks"].items():
            if "label" not in item:
                continue
            tag = item["label"]
            box = prepare.snapshot(root, item)
            case = box["case"]
            source = sealed_read(folder / tag / "reference.json")
            parent = source["value"]
            pin = plan["artifact_sha256"]
            if (
                source["plan"] != content_hash([pin, tag, item])
                or parent["scores"]["nmse"] != summary["cases"][tag]["initial"]
            ):
                raise ValueError("Wrong parent record")
            arms = summary["cases"][tag]["arms"]
            if set(config["policies"]) != set(arms):
                raise ValueError("Missing comparator")
            if tag not in records:
                packet = prepare.request(case, box["patterns"])
                if request[tag] != provider.worker.request(tag, **packet):
                    raise ValueError("Prompt does not match training parent")
                records[tag] = {
                    "request": request[tag],
                    "name": name,
                    "output": case["target"],
                    "panel": panel(case["rows"]),
                    "slots": box["slots"],
                    "adjustable_gains": box["gains"],
                    "formula": case["spec"]["formula"],
                    "reference": content_hash(parent),
                    "observations": [
                        {
                            "id": r["trajectory_id"],
                            "t": r["time"],
                            "y": r["observed"][case["target"]],
                        }
                        for r in parent["curves"]
                    ],
                    "scores": {
                        "parent": _arm(
                            case,
                            {
                                **parent,
                                "selected": case["spec"],
                                "edits": [],
                                "visits": [],
                                "solves": 0,
                            },
                        )
                    },
                }
            data = records[tag]
            if data["reference"] != content_hash(parent):
                raise ValueError("Parents differ")
            for k in config["policies"]:
                rec = sealed_read(folder / tag / k / "result.json")
                if (
                    rec["artifact_sha256"] != arms[k]["digest"]
                    or rec["value"]["arm"] != k
                    or rec["plan"]
                    != content_hash([pin, tag, k, proposals.get(tag, {}), parent])
                    or rec["value"]["solves"] != arms[k]["solves"]
                    or rec["value"]["scores"]["nmse"] != arms[k]["nmse"]
                ):
                    raise ValueError("Wrong fit record")
                data["scores"][k] = _arm(case, rec["value"])
            print("verified", tag, mode, flush=True)
    excluded = {k: v["status"] for k, v in index["tasks"].items() if "label" not in v}
    rows = [r["scores"] for r in records.values()]
    panels = defaultdict(list)
    for tag, record in records.items():
        panels[record["panel"]].append(tag)
    counts = {}
    for k in rows[0]:
        group = [r[k] for r in rows]
        counts[k] = {
            "improved": sum(r[k]["nmse"] < r["parent"]["nmse"] - 1e-12 for r in rows),
            "beats_small": sum(r[k]["nmse"] < r["small"]["nmse"] - 1e-10 for r in rows),
            "mean": fmean(q["nmse"] for q in group),
            "panel_mean": fmean(
                fmean(records[t]["scores"][k]["nmse"] for t in tags)
                for tags in panels.values()
            ),
            "mean16": fmean(q["nmse16"] for q in group),
            "max_scaled_change": max(q["max_scaled_change"] for q in group),
            "decisions": dict(Counter(v["status"] for q in group for v in q["visits"])),
            **{
                key: sum(q[key] for q in group)
                for key in (
                    "solves",
                    "screened",
                    "calls",
                    "unknown_calls",
                    "masked_replays",
                )
            },
        }
    nomination = {}
    if generated:
        nomination = {
            "requests": len(proposals),
            "accepted_slots": sum(len(p["forms"]) for p in proposals.values()),
            "usable_replies": sum(bool(p["forms"]) for p in proposals.values()),
            "new_bindings": sum(
                any(v["extra_bindings"] for v in row["combined"]["visits"])
                for row in rows
            ),
            "retained_outside_menu": {
                policy: sum(
                    any(
                        v["outside"] and v["status"] == "improved"
                        for v in row[policy]["visits"]
                    )
                    for row in rows
                )
                for policy in search.GENERATED
            },
        }
    return {
        "nominations": nomination,
        "labels": records,
        "panels": list(panels.values()),
        "excluded": excluded,
        "receipts": receipts,
        "proposals": proposals,
        "stats": counts,
    }


def render(obj: dict) -> str:
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("viewer.html").read_text()
    return template.replace("__FAMILY_DATA__", raw.replace("<", r"\u003c"))


def write(root: Path, generated: bool = False) -> None:
    data = collect(root, generated)
    known = root / "known" / "summary.json"
    if known.exists():
        fixed = sealed_read(known)
        data["known"] = fixed["cases"]
        short = known.parent / "shorter"
        if (short / "summary.json").exists():
            shorter = sealed_read(short / "summary.json")
            plan = sealed_read(short / "plan.json")
            if (
                plan["config"]["source"] != fixed["artifact_sha256"]
                or plan["artifact_sha256"] != shorter["plan"]
            ):
                raise ValueError("Wrong synthetic continuation")
            data["continuation"] = shorter["cases"]
    for mode, ref in data["receipts"].items():
        path = root / "shorter" / mode / "summary.json"
        if path.exists():
            short = sealed_read(path)
            if short["source"] != ref or set(short["cases"]) != set(data["labels"]):
                raise ValueError("Wrong training continuation")
            for label, policies in short["cases"].items():
                for policy, result in policies.items():
                    observed = data["labels"][label]["scores"][policy]
                    if result["status"] == "no addition":
                        if observed["terms"]:
                            raise ValueError("Missing comparison")
                    elif (
                        result["extension_train"] != observed["nmse"]
                        or result["term"] != observed["terms"][-1]
                    ):
                        raise ValueError("Different revision in comparison")
                    observed["shorter"] = result
    out = root / ("review-20b" if generated else "review")
    out.mkdir(exist_ok=True)
    fields = [
        "nmse",
        "worst",
        "nmse16",
        "max_scaled_change",
        "solves",
        "calls",
        "unknown_calls",
        "screened",
        "masked_replays",
        "model",
    ]
    extra = ["shorter_status", "shorter_agreement", "shorter_nmse", "shorter_fits"]
    with (out / "SCORES.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["label", "task", "output", "policy", *fields, "added_terms", *extra]
        )
        for key, rec in data["labels"].items():
            for arm, stats in rec["scores"].items():
                w.writerow(
                    [
                        key,
                        cell(rec["name"]),
                        cell(rec["output"]),
                        arm,
                        *[stats[k] for k in fields],
                        json.dumps(stats["terms"]),
                        *[
                            stats.get("shorter", {}).get(k, "")
                            for k in ("status", "agreement", "refit_train", "fits")
                        ],
                    ]
                )
    (out / "REPORT.html").write_text(render(data))
    audit = {k: v for k, v in data.items() if k != "labels"}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(json.dumps(audit["stats"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--generated", action="store_true")
    args = cli.parse_args()
    write(args.root, args.generated)
