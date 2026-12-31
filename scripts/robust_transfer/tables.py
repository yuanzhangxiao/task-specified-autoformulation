"""Read verified score and service records into portable long-form CSV tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import statistics


def _safe(value):
    """Retain numbers as numbers and avoid executable spreadsheet formulas."""
    if isinstance(value, str):
        if not value.isprintable() or value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise ValueError("CSV fields must be scalar")


def csv_bytes(records: list[dict]) -> bytes:
    if not records:
        raise ValueError("Missing table")
    stream = io.StringIO(newline="")
    columns = list(records[0])
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\r\n")
    writer.writeheader()
    for r in records:
        if set(r) != set(columns):
            raise ValueError("Nonrectangular table")
        writer.writerow({k: _safe(r[k]) for k in columns})
    return stream.getvalue().encode("utf-8")


def comparison_rows(key, measures):
    """Keep the absolute and relative intervals with the family omissions."""
    arm, base = key.split("-")
    for metric in ("nmse", "A", "B"):
        row = measures[metric]
        bounds = row["sensitivity"]
        rel = bounds["relative"] or [None, None]
        yield {
            "method": arm,
            "compare_to": base,
            "metric": metric,
            "mean_difference": row["mean_change"],
            "relative_difference": row["relative"],
            "median_difference": row["median_change"],
            "lower": bounds["absolute"][0],
            "upper": bounds["absolute"][1],
            "relative_lower": rel[0],
            "relative_upper": rel[1],
            "relative_valid_resamples": bounds["valid"],
            "leave_family_out_min": bounds["leave_range"][0],
            "leave_family_out_max": bounds["leave_range"][1],
            **{k: row["outcome"].get(k, 0) for k in ("win", "tie", "loss")},
            **{k: row["material"].get(k, 0) for k in ("gain", "small", "harm")},
        }


def method_rows(scored):
    for method, r in scored["summary"]["methods"].items():
        yield {
            "method": method,
            "events": r["events"],
            "mean_nmse": r["mean"],
            "median_system_nmse": r["median"],
            "worst_system_nmse": r["worst"],
            "worst_event_nmse": r["worst_event"],
            "effect_a_nmse": r["effects"]["A"],
            "effect_b_nmse": r["effects"]["B"],
            "supported": r["supported"],
            **{
                k: r["served"].get(k, 0)
                for k in ("primary", "archived", "numerical", "persistence")
            },
        }


def fit_rows(system, tag, score, entry):
    key = system | {"arm": tag}
    fitted = key | {
        "model_digest": entry["model"],
        "training_nmse": entry["training_nmse"],
        "formal": entry["formal"],
        "starts": entry["total_starts"] if "total_starts" in entry else entry["starts"],
        "calls": entry["total_calls"] if "total_calls" in entry else entry["calls"],
        **{
            name: entry.get(name)
            for name in (
                "added_starts",
                "added_calls",
                "added_audits",
                "screens",
                "removals",
                "linear_solves",
                "archive_reviews",
                "archive_eligible",
                "numeric_available",
                "link",
                "reduced",
            )
        },
        "mean_nmse": score["nmse"],
        "effect_a_nmse": score["effects"]["A"]["nmse"],
        "effect_b_nmse": score["effects"]["B"]["nmse"],
    }
    events = []
    targets = []
    for slot, e in score["events"].items():
        record = key | {"slot": slot}
        events.append(
            record
            | {
                "nmse": e["nmse"],
                "route": e["route"],
                "supported": e["supported"],
                "primary_failure": e["fallback"],
                "primary_issues": " | ".join(e["issues"]),
                "rejected": e["rejected"],
            }
        )
        targets.extend(
            record | {"target": target, "nmse": value}
            for target, value in e["targets"].items()
        )
    return fitted, events, targets


def structure_rows(row, diagnostic):
    for arm, detail in row["models"].items():
        sizes = detail["size"] or [None] * 3
        yield {
            "repetition": row["rep"],
            "method": arm,
            "hidden": sizes[0],
            "processes": sizes[1],
            "coefficients": sizes[2],
            "history_floor": detail["floor"],
            "boundary": detail["boundary"],
            "failed_events": detail["failed"],
            "initial_material_gap": diagnostic["material"],
            "direct_trial": diagnostic["added"],
            "reduction_comparison": row["category"],
            "compact_size_vs_routed": row["size_change"],
        }


def panel(tables, label, folder, pin):
    """Take a single digest per panel and verify the referenced study chain."""
    path = folder / "analysis"
    report = ids.read(path / "ledger.json", pin)
    score = ids.read(path / "recount.json", report["recount"])
    train = ids.read(path / "training.json", score["inputs"]["assigned"])
    info = ids.read(path / "profiles.json", report["profiles"])
    if info["training"] != train["training"]:
        raise ValueError("Mixed panels")
    tables["sources"].append(
        {
            "panel": label,
            "ledger": pin,
            "profiles": report["profiles"],
            "recount": report["recount"],
            "training": train["training"],
            "training_evidence": score["inputs"]["assigned"],
            "forecast_sha256": score["inputs"]["issued"],
            "reference_sha256": score["inputs"]["truth"],
            "tables_code": ids.sha(Path(__file__)),
        }
    )
    heading = {"panel": label}
    tables["methods"].extend(heading | a for a in method_rows(score))
    summaries = score["summary"]["comparisons"]
    if set(summaries) != set(statistics.PAIRS):
        raise ValueError("Missing comparison")
    for name, r in summaries.items():
        tables["comparisons"].extend(heading | a for a in comparison_rows(name, r))
        for metric in ("nmse", "A", "B"):
            item = r[metric]
            for family, contribution in item["family_contribution"].items():
                tables["families"].append(
                    heading
                    | {
                        "comparison": name,
                        "metric": metric,
                        "family": family,
                        "contribution": contribution,
                        "change_without_family": item["sensitivity"]["leave_out"][
                            family
                        ],
                    }
                )
    systems = {
        key: heading | {"system": key, "family": f}
        for key, f in score["families"].items()
    }
    for key, cells in score["cases"].items():
        for tag, cell in cells.items():
            fitted, events, targets = fit_rows(
                systems[key], tag, cell, train["cases"][key][tag]
            )
            tables["fits"].append(fitted)
            tables["events"].extend(events)
            tables["targets"].extend(targets)
    for row in report["assignments"]:
        key = row["key"]
        d = train["diagnostics"][key + "/s" + str(row["rep"])]
        tables["structures"].extend(systems[key] | a for a in structure_rows(row, d))


def bundle(tables: dict) -> bytes:
    """Stable entry order and timestamps. Fixed schema filenames only."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, rows in sorted(tables.items()):
            if not name.isascii() or not name.isalpha():
                raise ValueError("Bad member name")
            member = zipfile.ZipInfo(name + ".csv")
            member.compress_type = zipfile.ZIP_DEFLATED
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member, csv_bytes(rows))
    return output.getvalue()


def run(dest: Path, studies):
    tables = defaultdict(list)
    used = set()
    for label, root, pin in studies:
        if not label or label in used or _safe(label) != label:
            raise ValueError("Distinct panel titles required")
        panel(tables, label, Path(root), pin)
        used.add(label)
    if not used:
        raise ValueError("No panels")
    raw = bundle(tables)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, dest)
    if dest.is_symlink() or dest.read_bytes() != raw:
        raise ValueError("Use an unused destination for a different archive")
    return {"sha256": ids.sha(dest), "rows": {k: len(v) for k, v in tables.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--study",
        nargs=3,
        action="append",
        required=True,
        metavar=("TITLE", "ROOT", "LEDGER"),
    )
    args = parser.parse_args()
    print(json.dumps(run(args.dest, args.study), sort_keys=True))


if __name__ == "__main__":
    main()
