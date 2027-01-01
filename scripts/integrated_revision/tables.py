"""Generate verifiable, human-readable training, event and transfer ledgers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import comparison, panels


def _value(x):
    """Serialize secondary details without arbitrary Python expressions."""
    if isinstance(x, (list, dict)):
        return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if isinstance(x, str) and x.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + x
    return x


def _csv(path, values, verify):
    if not values:
        raise ValueError("Headerless table")
    columns = list(values[0])
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for row in values:
        if set(row) != set(columns):
            raise ValueError("Column drift")
        w.writerow({k: _value(x) for k, x in row.items()})
    raw = out.getvalue().encode("utf-8")
    if not verify and not path.exists() and not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as s:
            s.write(raw)
    if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
        raise ValueError("Missing or changed table")
    return {"rows": len(values), "sha256": hashlib.sha256(raw).hexdigest()}


def reconcile(ledger, metrics):
    summary = panels.group_summaries(ledger["paired_fits"], ledger["paired_events"])
    for label, item in metrics["changes"].items():
        check = summary["all"][label]
        if (
            check["events"] != item["events"]
            or check["fits"] != item["fits"]
            or check["same_curve"] != item["same_curve"]
        ):
            raise ValueError("Mismatched service or errors")
    for name, methods in sorted(metrics["systems"].items()):
        for label, values in sorted(methods.items()):
            ledger["systems"].append(
                {
                    "system": name,
                    "family": metrics["families"][name],
                    "method": label,
                    **values,
                }
            )
    for group, pairs in sorted(summary.items()):
        for label, data in sorted(pairs.items()):
            rec = {k: v for k, v in data.items() if k not in {"events", "fits"}}
            for field in ("fits", "events"):
                ledger["summary"].append(
                    {
                        "group": group,
                        "contrast": label,
                        "unit": field,
                        **rec,
                        **data[field],
                    }
                )
    return summary


def run(
    analysis,
    diagnostic,
    metrics,
    scores,
    dest,
    *,
    passive=None,
    history=None,
    verify=False,
):
    """Join separate hashes only after the metrics and training choices are final."""
    if (
        (passive is None) != (history is None)
        or any(
            dest.resolve().is_relative_to(v.resolve())
            for v in (analysis, metrics, passive)
            if v is not None
        )
        or dest.is_symlink()
    ):
        raise ValueError(
            "Separate tables and supply the exact passive pair if available"
        )
    train = p.load(analysis / "summary.json", diagnostic)
    review = p.load(analysis / "registration.json", train["analysis"])
    result = p.load(metrics / "result.json", scores)
    measurement = p.load(metrics / "plan.json", result["plan"])
    previous = p.load(passive / "report.json", history) if passive else None
    if review["training"] != measurement["training"] or (
        previous and previous["jobs"].keys() != train["jobs"].keys()
    ):
        raise ValueError("Different training inputs")
    outcomes = {}
    for k, credential in sorted(result["cases"].items()):
        block = p.load(metrics / "cases" / (k + ".json"), credential)
        if (
            block["plan"] != result["plan"]
            or block["system"] != k
            or block["family"] != result["families"][k]
        ):
            raise ValueError("Wrong packet or grouping")
        outcomes[k] = block["scores"]
    if comparison.aggregate(outcomes) != result["systems"]:
        raise ValueError("Changed metrics")
    ledger = defaultdict(list)
    for name, tag in sorted(train["jobs"].items()):
        study = p.load(analysis / "cases" / (name + ".json"), tag)
        if study["job"] != name or study["analysis"] != train["analysis"]:
            raise ValueError("Wrong training arm")
        old = None
        if previous:
            v = p.load(passive / "cases" / (name + ".json"), previous["jobs"][name])
            if v["job"] != name or v["plan"] != previous["plan"]:
                raise ValueError("Historical identity mismatch")
            old = v["result"]
        system = name.split("/")[0]
        panels.record(
            ledger, name, result["families"][system], study, outcomes[system], old
        )
    if len(ledger["fits"]) != sum(map(len, outcomes.values())):
        raise ValueError("Missing fits")
    groups = reconcile(ledger, result)
    saved = {
        k: _csv(dest / (k + ".csv"), rows, verify)
        for k, rows in sorted(ledger.items())
        if rows
    }
    return p.save(
        dest / "review.json",
        {
            "report": scores,
            "analysis": diagnostic,
            "training": review["training"],
            "history": history,
            "modules": {
                m.__name__: ids.sha(Path(m.__file__)) for m in (comparison, panels)
            }
            | {"tables": ids.sha(Path(__file__))},
            "groups": groups,
            "files": saved,
        },
        verify=verify,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "analysis",
        "diagnostic",
        "metrics",
        "scores",
        "dest",
        "passive",
        "history",
    ):
        ap.add_argument(
            "--" + k,
            type=Path if k in {"analysis", "metrics", "dest", "passive"} else str,
            required=k not in {"passive", "history"},
        )
    ap.add_argument("--verify", action="store_true")
    print(run(**vars(ap.parse_args())))


if __name__ == "__main__":
    main()
