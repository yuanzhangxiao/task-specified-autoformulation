"""Publish repeatable aggregate scores and one row per assessment, after unblinding."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import (
    audit,
    bank,
    exchange,
    illustrate,
    metrics,
    scale,
    scale_study,
    simulate,
    storage,
    stress,
)

ARITHMETIC = "3e696713eaa786fae0a716078feeb743a21e4b2d2fcf72ac7a4bbabb984f571a"
PRIOR = "435111614f198476e508c4d5dd1825d14297f2cf199403cc7a53f7a286c9309f"


def flat_csv(rows):
    """All values are typed results, never user-supplied expressions."""
    s = io.StringIO()
    out = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return s.getvalue().encode()


def write_once(path, raw):
    digest = hashlib.sha256(raw).hexdigest()
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".partial")
        if tmp.is_symlink():
            raise ValueError("Linked partial file")
        tmp.write_bytes(raw)
        tmp.replace(path)
    if ids.sha(path) != digest:
        raise ValueError("Evidence changed")
    return digest


def counts(root):
    cfg = storage.settings()
    groups = defaultdict(list)
    for v in simulate.checked(root / "simulation", audit.receipts()["simulation"]):
        for j, row in enumerate(v["rows"], v["start"]):
            for k in cfg["banks"]:
                groups[v["scenario"], k].append(
                    {"label": v["truth"], "block": f"{v['truth']}{j:04d}", **row[k]}
                )
    result = defaultdict(dict)
    records = []
    for (name, method), rows in groups.items():
        scores = metrics.summary(
            rows, "ordered", ("ordinary", "energy", "posterior"), cfg=cfg, stratify=True
        )
        y = metrics.truth(rows)
        d = metrics.depth(rows, "ordered")
        scores["false_intervals"] = {
            k: metrics.interval(**{w: q[w] for w in ("k", "n")})
            for k, q in scores["primary"].items()
            if k in ("false_n", "false_c", "memory_power")
        }
        scores["family_warnings"] = {}
        for i, label in enumerate(bank.CLASSES):
            flags = np.array([a["warning"] for a in rows])
            scores["family_warnings"][label] = metrics.rate(flags, y == i)
        if method != "broad":
            broad = metrics.depth(groups[name, "broad"], "ordered")
            scores["broad_minus_self"] = metrics.paired(
                y, broad, d, [r["block"] for r in rows], y
            )
        result[name][method] = scores
        for r in rows:
            records.append(
                {
                    "scenario": name,
                    "menu": method,
                    "within_scenario": r["block"],
                    "truth": r["label"],
                    **r["decisions"],
                    "p_family": r["family_p"],
                    "warning": int(r["warning"]),
                    "withheld": "+".join(r["withhold"]),
                    **{
                        f"conditional_p_{k}": p
                        for k, p in zip(bank.CLASSES, r["raw"] + [None], strict=False)
                    },
                }
            )
    return dict(result), records


def stress_results(root):
    cfg = exchange.settings()
    groups = defaultdict(list)
    table = []
    for a in stress.checked(root / "stress", audit.receipts()["stress"]):
        label = a["truth"]
        for j, observations in enumerate(a["rows"], a["start"]):
            for key, rec in observations.items():
                block = f"{label}{j:04d}"
                groups[key].append({"label": label, "block": block, "decisions": rec})
                table.append({"law": key, "system": block, "truth": label, **rec})
    return (
        {
            key: metrics.summary(
                rows, cfg["primary"], cfg["comparisons"], stratify=True
            )
            for key, rows in groups.items()
        },
        table,
    )


def external_records(rows, second=False):
    table = []
    for r in rows:
        keys = ("id", "family", "label", "stratum", "block")
        common = {k: r[k] for k in keys}
        info = (
            {"noise": r["noise"], "exchangeable": int(r["exchangeable"])}
            if second
            else {
                "size": len(r["submission"]["keep"]),
                "survive": "".join(r["submission"]["keep"]),
                "withheld": "+".join(r["withhold"]),
                "p_family": r["family_p"],
                **{
                    f"p_{k}": v
                    for k, v in zip(
                        bank.CLASSES, r["submission"]["prob"] or [None] * 3, strict=True
                    )
                },
                **{
                    f"conditional_p_{k}": v
                    for k, v in zip(bank.CLASSES, r["raw"], strict=True)
                },
            }
        )
        table.append({**common, **info, **r["decisions"]})
    return table


def design_records(report):
    return [
        {
            "presentation": key,
            "panel": r["panel"],
            "observations": r["observation_error"],
            "events": r["events"],
            **p,
        }
        for key, r in report["rows"].items()
        for p in r["designs"]
    ]


def scale_records(root):
    cfg = scale.settings()
    samples = []
    for i in range(0, cfg["per_truth"], cfg["batch"]):
        block = json.loads((root / "prior" / "blocks" / f"{i}.json").read_text())[
            "value"
        ]
        for key, rec in block.items():
            n = cfg["batch"]
            for j, choice in enumerate(rec["robust"]):
                label = bank.CLASSES[j // n]
                samples.append(
                    {
                        "strength": key,
                        "system": f"{label}{i + j % n:04d}",
                        "truth": label,
                        "survive": "".join(
                            v
                            for v, b in zip(
                                bank.CLASSES, scale.INSIDE[choice - 1], strict=True
                            )
                            if b
                        ),
                        "minimal_resolved": int(rec["minimal"][j]),
                        "max_numerical_gap": rec["numerical_gap"][j],
                        **{
                            f"{kind}_{k}": rec[kind][j][idx]
                            for kind in ("lower", "upper")
                            for idx, k in zip((0, 1, 3), bank.CLASSES, strict=True)
                        },
                        **{
                            f"{kind}_{k}": v
                            for kind in ("unit", "mixture", "oracle")
                            for k, v in zip(bank.CLASSES, rec[kind][j], strict=True)
                        },
                    }
                )
    return samples


def run(root: Path, first: Path, second: Path, out: Path):
    with _lock(out):
        record = {**audit.receipts(), "prior": PRIOR, "arithmetic": ARITHMETIC}
        plan = storage.bind(
            out,
            record,
            "illustrate",
            "tabulate",
            "metrics",
            "audit",
            "stress",
            "simulate",
            "exchange",
            "challenge",
            "scale",
            "scale_study",
            "numerics",
            "transfer",
        )
        computed = ids.read(root / "arithmetic" / "summary.json", ARITHMETIC)
        if any(v["changed"] for v in computed["counts"].values()):
            raise ValueError("Numeric replay decisions differ")
        base = audit.verified(root, first, "blind")
        scores, rows = audit.blind(base)
        alternate, second_rows = audit.robust(audit.verified(root, second, "exchange"))
        opportunities = audit.opportunities(root)
        study, simdata = counts(root)
        control, stressdata = stress_results(root)
        prior = scale_study.checked(root / "prior", PRIOR)
        cases = illustrate.examples(base)
        exports = {"examples.json": storage.export(out / "examples.json", cases)}
        for name, col in [
            ("first", external_records(rows)),
            ("second", external_records(second_rows, True)),
            ("designs", design_records(opportunities)),
            ("simulation", simdata),
            ("stress", stressdata),
            ("prior", scale_records(root)),
        ]:
            raw = flat_csv(col)
            path = name + ".csv"
            if len(col) > 10000:
                path += ".gz"
                raw = gzip.compress(raw, mtime=0)
            exports[path] = write_once(out / path, raw)
        sealed = ids.write(
            out / "summary.json",
            {
                "plan": plan,
                "receipts": record,
                "exports": exports,
                "blind": scores,
                "exchange": alternate,
                "design": opportunities,
                "simulation": study,
                "stress": control,
                "prior": prior,
                "arithmetic": computed,
            },
        )
        return {"evidence": sealed[ids.DIGEST], "tables": len(exports)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "first", "second", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
