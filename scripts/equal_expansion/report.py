"""Offline review, including every new schedule and the selected equations."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read

from . import analysis, assess, binding_check, breadth, breadth_check, overview, prefix

PLOTS = (*analysis.PRIMARY, "deterministic_time")
HERE = Path(__file__).parent


def csv_bytes(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _trim(row: dict) -> dict:
    """Keep original numbers for comparisons. Round only displayed waveforms."""
    draws = {}
    for tag, item in row["draws"].items():
        scores = {}
        for arm in PLOTS:
            result = item["scores"][arm]
            scores[arm] = {
                k: result[k]
                for k in (
                    "curve",
                    "training",
                    "fresh",
                    "effect_relative_error",
                    "terms",
                    "formula",
                )
            }
        draws[tag] = {
            "seed": item["response"]["seed"],
            "forms": item["response"]["forms"],
            "seconds": item["response"]["seconds"],
            "scores": scores,
            "blocks": item["allowance"]["blocks"],
            "chosen": item["allocation"]["combined"]["chosen_block"],
            "losses": item["allocation"]["combined"]["training_by_block"],
            "pooled": {
                key: item["scores"]["combined_pooled"][key]
                for key in ("training", "fresh", "terms", "formula")
            },
        }
    series = row["series"]
    return {
        "draws": draws,
        "law": row["law"],
        "shape": row["shape"],
        "clue": row["clue"],
        "fixed": row["fixed"],
        "time": series["time"],
        "scale": row["scale"],
        "observed": np.round(series["observed"], 7).tolist(),
        "curves": {k: np.round(v, 7).tolist() for k, v in series["curves"].items()},
    }


def _tables(data: dict) -> dict[str, bytes]:
    rollouts = []
    summaries = []
    models = {}
    placements = []
    event_scores = []
    for key, row in data.items():
        ident = {
            "case": key,
            "group": row["law"]["group"],
            "scale": row["law"]["scale"],
        }
        report = ident.copy()
        methods = next(iter(row["draws"].values()))["scores"]
        for name in methods:
            losses = [v["scores"][name]["fresh"] for v in row["draws"].values()]
            report[name] = fmean(losses)
            if name in PLOTS:
                report[name + "_range"] = max(losses) - min(losses)
        summaries.append(report)
        models[key] = {k: v for k, v in row.items() if k != "series"}
        for j, draw in row["draws"].items():
            item = ident | {"repetition": int(j) + 1, "seed": draw["response"]["seed"]}
            for arm, trial in draw["scores"].items():
                budget = draw["allocation"].get(arm, {})
                usage = draw["allowance"]
                rollouts.append(
                    item
                    | {
                        "method": arm,
                        "training": trial["training"],
                        "new": trial["fresh"],
                        "rate_error": trial["effect_relative_error"],
                        "matching_term": trial["selected_match"],
                        "offered_match": budget.get("offered_match"),
                        "subsets": budget.get("supports"),
                        "uses_reserve": any(
                            t["source"] == "reserve" for t in trial["terms"]
                        ),
                        "terms": len(trial["terms"]),
                    }
                )
            placements.append(
                item
                | usage
                | {
                    "valid_families": len(draw["response"]["forms"]),
                    "status": draw["response"]["provider"]["status"],
                    "winner_in_combined": ("20b", "deterministic")[
                        draw["allocation"]["combined"]["chosen_block"]
                    ],
                }
            )
            for n in range(len(row["series"]["observed"])):
                event_scores.append(
                    item
                    | {"schedule": n + 1}
                    | {name: v["event_nmse"][n] for name, v in draw["scores"].items()}
                )
    return {
        "equation-means.csv": csv_bytes(summaries),
        "draws.csv": csv_bytes(rollouts),
        "schedules.csv": csv_bytes(event_scores),
        "compute.csv": csv_bytes(placements),
        "model-details.json.gz": gzip.compress(
            json.dumps(models, allow_nan=False).encode(), mtime=0
        ),
        "curves.json.gz": gzip.compress(
            json.dumps(
                {k: v["series"] for k, v in data.items()}, allow_nan=False
            ).encode(),
            mtime=0,
        ),
    }


def _broad_tables(data: dict) -> dict[str, bytes]:
    """Keep supplementary scores and equations separate from the first schedules."""
    rows = []
    for key, law in data.items():
        for tag, draw in law["draws"].items():
            for arm, trial in draw["scores"].items():
                rows.append(
                    {
                        "case": key,
                        "group": law["group"],
                        "repetition": int(tag) + 1,
                        "seed": draw["seed"],
                        "method": arm,
                        "subsets": trial["subsets"],
                        "training": trial["training"],
                        "new": trial["fresh"],
                        "winning_block": trial["block"] + 1,
                        "uses_20b": any(t["source"] == "20b" for t in trial["terms"]),
                        "quadrature_change": trial["integration_change"],
                    }
                )
    return {
        "broader-draws.csv": csv_bytes(rows),
        "broader-models-and-scores.json.gz": gzip.compress(
            json.dumps(data, allow_nan=False).encode(), mtime=0
        ),
    }


def html(results: dict, data: dict) -> str:
    text = json.dumps(
        {"summary": results, "cases": {k: _trim(row) for k, row in data.items()}},
        separators=(",", ":"),
        allow_nan=False,
    )
    # Even if a future formula grammar changes, no generated text may end the data tag.
    return (
        (HERE / "report.html")
        .read_text()
        .replace(
            "<!--STUDY-->",
            text.replace("<", r"\u003c")
            .replace(">", r"\u003e")
            .replace("&", r"\u0026"),
        )
    )


def export(root: Path) -> dict:
    receipt, data = assess.load(root)
    result = analysis.analyze(data, receipt["calls"])
    replay = sealed_read(root / "verification/summary.json")
    verification = sealed_read(root / "verification/plan.json")
    if (
        verification["assessment"] != receipt["artifact_sha256"]
        or verification["artifact_sha256"] != replay["plan"]
    ):
        raise ValueError("Verification is for a different evaluation")
    result["verification"] = replay["results"]
    result["novel_inputs"] = prefix.audit(root, data, PLOTS)
    result["receipts"] = {
        kind: sealed_read(root / kind / "summary.json")["artifact_sha256"]
        for kind in (
            "prompts",
            "baseline",
            "paired",
            "timing",
            "assess",
            "verification",
        )
    }
    result["receipts"]["allowances"] = sealed_read(root / "timing/decisions.json")[
        "artifact_sha256"
    ]
    folder = root / "report"
    with _lock(folder):
        files = _tables(data)
        if (root / "order-results").exists():
            order = binding_check.load(root, receipt)
            result["order"] = order["results"]
            result["receipts"]["order-results"] = order["artifact_sha256"]
            files["order-audit.json"] = json.dumps(
                order, indent=2, allow_nan=False
            ).encode()
        if (root / "broader-results").exists():
            receipt_extra, broader = breadth_check.load(root)
            if set(broader) != set(data) or any(
                broader[k]["schedules"] == data[k]["schedules"]
                or broader[k]["group"] != data[k]["law"]["group"]
                for k in data
            ):
                raise ValueError("Expected the same equations and new schedules")
            result["breadth"] = breadth_check.summarize(broader)
            result["receipts"]["broader-results"] = receipt_extra["artifact_sha256"]
            files.update(_broad_tables(broader))
            files[breadth.PLAN.name] = breadth.PLAN.read_bytes()
            result["examples"] = {}
            for key, first, second in overview.EXAMPLES:
                law, _, draw, schedule = overview.example(data, first, second)
                result["examples"][key] = {
                    "case": law,
                    "seed": draw["response"]["seed"],
                    "schedule": schedule + 1,
                }
            files["overview.png"] = overview.make(result, data)
        files.update(
            {
                "REPORT.html": html(result, data).encode(),
                "results.json": json.dumps(result, indent=2, allow_nan=False).encode(),
            }
        )
        for name in (
            "PHASE_C_EQUAL_EXPANSION_PLAN.md",
            "PHASE_C_EXPANSION_TIME_CHECK.md",
        ):
            files[name] = (HERE.parents[1] / "docs" / name).read_bytes()
        files["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(raw).hexdigest()}  {file}\n"
            for file, raw in sorted(files.items())
        ).encode()
        for key, contents in files.items():
            (folder / key).write_bytes(contents)
        with ZipFile(root / "equal-expansion.zip", "w") as bundle:
            for key, contents in sorted(files.items()):
                bundle.writestr(ZipInfo(key), contents, compress_type=ZIP_DEFLATED)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    s = export(args.root)
    print(
        json.dumps(
            {k: v["mean"] for k, v in s["results"]["all"]["methods"].items()}, indent=2
        )
    )
