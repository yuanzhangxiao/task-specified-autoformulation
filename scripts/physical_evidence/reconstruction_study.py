"""Audit recoverability from public signals at fixed positions after selection."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.revise import record

from . import archive, grid_study, reconstruction, report


def _source() -> dict:
    return {
        "adapter": ids.sha(Path(__file__)),
        "operation": ids.sha(Path(reconstruction.__file__)),
        "reader": ids.sha(Path(grid_study.__file__)),
        "design": report.release()["DESIGN"],
    }


def _features(d: dict) -> tuple[dict, dict]:
    terms, skipped = reconstruction.menu(np.asarray(d["proxy"], float), d["lengths"])
    meta = {
        "excluded_log_columns": skipped,
        "excluded_reason": "zero_or_changing_sign",
        "terms": [
            [j, method, lag, ids.content_hash(v.tolist())]
            for (j, method, lag), v in sorted(terms.items())
        ],
    }
    return terms, meta


def _public_names(first: dict) -> list[str]:
    return sorted(
        first["inputs"] | first["auxiliaries"] | first["covariates"] | first["targets"]
    )


def plan(source: Path, root: Path, verify: bool = False) -> str:
    """No supplemental sensor readings or measurements in this step."""
    archive.disjoint(source, root)
    work, out = root / "replay", root / "reconstruction"
    pins = report.release()
    design = ids.read(work / "design.json", pins["DESIGN"])
    training = ids.read(source / "training/lock.json", pins["TRAINING"])
    labels = ids.read(source / "physical/interpretations.json", pins["INTERPRETATIONS"])
    if (
        design["code"] != archive.files()
        or design["training"] != pins["TRAINING"]
        or design["interpretations"] != pins["INTERPRETATIONS"]
    ):
        raise ValueError("Different decisions or reader")
    roster = {}
    with _lock(out):
        for key, tag in sorted(design["cases"].items(), reverse=verify):
            d = ids.read(work / "cases" / key / "design.json", tag)
            item = {"reference": tag}
            if d["status"] == "nominated":
                t, _, _ = archive._read(
                    source, key, training, labels, design["primary"]
                )
                if not np.array_equal(archive.public_proxy(t.rows), d["proxy"]):
                    raise ValueError("Different public signals")
                item["columns"] = _public_names(t.rows[0])
                item["features"] = _features(d)[1]
            roster[key] = record(out / "cases" / key, "plan", item, verify)
        return record(out, "plan", {"method": _source(), "cases": roster}, verify)


def _compare(d: dict, item: dict, clean: dict, audits: dict) -> dict:
    terms, meta = _features(d)
    if meta != item["features"]:
        raise ValueError("Uncommitted feature")
    groups = d["sampling"]
    _, traces = archive.assessment_data(d, audits, "refined", groups["complete"])
    target = traces["proposed"]
    obs = next(iter(audits.values()))["observations"]
    sensor = np.asarray(obs[clean["sensor"]], float)
    first = np.array(d["proxy"])[:, 0] == 0
    if first.sum() != len(d["lengths"]):
        raise ValueError("Unexpected restart locations")
    reports = {}
    for name, ix in (
        ("panel", groups["assessment"]["2"]["indices"]),
        ("grid", groups["complete"]),
    ):
        result = []
        for (j, kind, lag), v in sorted(terms.items()):
            errors = reconstruction.score(
                v, sensor, target, groups["pilot"], ix, first, clean["unit"]
            )
            result.append(
                {"source": item["columns"][j], "method": kind, "lag": lag, **errors}
            )
        reports[name] = result
    return reports


def _csv(rows: list[dict]) -> str:
    table = io.StringIO()
    fields = [
        "system",
        "sensor",
        "panel",
        "source",
        "method",
        "lag",
        "status",
        "sensor_error",
        "state_error",
        "excluding_starts",
        "pilot_transfer",
        "intercept",
        "slope",
    ]
    writer = csv.DictWriter(table, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in sorted(rows, key=lambda r: r["system"]):
        for panel, terms in row.get("checks", {}).items():
            for term in terms:
                plain = {
                    k: term.get(k)
                    for k in (
                        "source",
                        "method",
                        "lag",
                        "status",
                        "excluding_starts",
                        "pilot_transfer",
                    )
                }
                zero, slope = term.get("map", [None, None])
                plain.update(
                    system=row["system"],
                    sensor=row["sensor"],
                    panel=panel,
                    sensor_error=term.get("sensor"),
                    state_error=term.get("state"),
                    intercept=zero,
                    slope=slope,
                )
                writer.writerow(
                    {
                        k: "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "@", "+", "-"))
                        else v
                        for k, v in plain.items()
                    }
                )
    return table.getvalue()


def run(source: Path, root: Path, pin: str, verify: bool = False) -> str:
    archive.disjoint(source, root)
    out = root / "reconstruction"
    locked = ids.read(out / "plan.json", pin)
    if locked["method"] != _source():
        raise ValueError("Different reconstruction protocol")
    cases = {}
    rows = []
    with _lock(out):
        for key, system, result, d, details in grid_study.records(
            source, root / "replay", report.release()["RESULTS"], reverse=verify
        ):
            folder = out / "cases" / key
            spec = ids.read(folder / "plan.json", locked["cases"][key])
            if spec["reference"] != d[ids.DIGEST]:
                raise ValueError("Different question")
            row = {
                "system": system,
                "main": result[ids.DIGEST],
                "status": result["status"],
                "plan": pin,
            }
            if details:
                _, c, audits, _ = details
                row.update(sensor=c["sensor"], checks=_compare(d, spec, c, audits))
            rows.append(row)
            cases[key] = record(folder, "outcome", row, verify)
        if set(cases) != set(locked["cases"]):
            raise ValueError("Incomplete roster")
        report.publish(root, {"RECONSTRUCTION.csv": _csv(rows)}, verify)
        return record(
            out,
            "manifest",
            {
                "plan": pin,
                "cases": cases,
                "table": ids.sha(root / "RECONSTRUCTION.csv"),
            },
            verify,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pin")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    pinned = plan(args.source, args.root, args.verify)
    print(pinned)
    if args.pin is not None:
        if args.pin != pinned:
            raise ValueError("Reconstruction plan differs")
        print(run(args.source, args.root, args.pin, args.verify))


if __name__ == "__main__":
    main()
