"""Reconcile the sealed study with the independent reader after unblinding.

This file and all evaluator-only imports are downstream of the submitted file.
None is imported by the constructor, reviewer or study launcher.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment import storage

from . import study, task

CONFIG = task.ROOT / "configs/phase_c_constructed_receipts_v1.json"
PIN = "baac0c0133930b1f17740e30c4e10aaba34381c26fed1853c99927353e2d0727"


@dataclass(frozen=True)
class Evidence:
    scores: dict
    rows: list[dict]
    issued: dict
    private: dict
    packets: dict
    outcomes: dict


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_votes(submitted, methods, truth, exception):
    """Validate even those entries too close to 1 for an exact binary sum."""
    ids.exact(submitted, set(methods))
    eps = 128 * np.finfo(float).eps
    overshoot = {}
    for arm, rows in submitted.items():
        ids.exact(rows, set(truth))
        for key, row in rows.items():
            ids.exact(row, {"prob", "keep", "reason"})
            check(
                row["keep"] in [list("NCH"), list("CH"), ["H"]], "Invalid ordered set"
            )
            p = row["prob"]
            if p is None:
                continue
            check(
                len(p) == 3
                and all(type(v) in (int, float) and 0 <= v <= 1 + eps for v in p)
                and abs(sum(p) - 1) < 1e-8,
                "Invalid probabilities",
            )
            if max(p) > 1:
                overshoot.setdefault(arm, {})[key] = max(p) - 1
    check(
        overshoot == exception["excess_by_arm_and_id"]
        and exception["validation_copy_upper_tolerance"] == eps
        and exception["scores_use_original_bytes"],
        "Different roundoff exception",
    )


def load(root: Path, folder: Path) -> Evidence:
    """Require an already scored submission tied to the public and private panels."""
    pin = storage.read(CONFIG, PIN)
    scores = storage.read(folder / "scored" / "summary.json", pin["score"])
    exception = storage.read(folder / "scored" / "roundoff.json", pin["roundoff"])
    reg, manifest = study.public(folder, study.BLIND)
    lock = {
        "protocol": study.BLIND.protocol,
        "manifest": study.BLIND.manifest,
        "count": len(manifest),
        "bank": pin["bank"],
        "release": pin["release"],
        "submission": pin["submission"],
        "b": reg["b"],
    }
    check(lock == scores["lock"] == exception["lock"], "Broken submission receipt")
    sub = storage.read(root / "submission.json", pin["submission"])["methods"]
    frozen = storage.read(root / "bank.json", pin["bank"])
    ids.read(root / "plan.json", frozen["plan"])
    check(
        ids.sha(root / "plan.json") == frozen["plan_file"],
        "Changed implementation manifest",
    )
    assessed = storage.read(root / "assessed.json", pin["assessed"])
    ids.read(root / "assessment-plan.json", assessed["parent"])
    check(assessed["submission"] == pin["submission"], "Supplemental rows disagree")
    outcomes = study.released(
        folder, reg, manifest, study.BLIND, pin["bank"], pin["release"]
    )
    truth = storage.read(folder / "private" / "truth.json", reg["truth"])
    private = storage.read(
        folder / "private" / "registration.json", reg["registration"]
    )
    for names in (frozen["rows"], assessed["rows"], truth):
        ids.exact(names, set(manifest))
    verify_votes(sub, task.settings()["methods"], truth, exception)
    records = []
    issued = {}
    packets = {}
    for key, digest in sorted(manifest.items()):
        packet = storage.read(folder / "public" / (key + ".json"), digest)
        a = frozen["rows"][key]
        u = storage.read(root / "issued" / (key + ".json"), a["file"])
        r = storage.read(root / "assessed" / (key + ".json"), assessed["rows"][key])
        for v, link in [(u, frozen["plan"]), (r, assessed["parent"])]:
            ids.check(v, v[ids.DIGEST])
            check(v["plan"] == content_hash([link, key, digest]), "Crossed stage rows")
        check(a["value"] == content_hash(u["value"]), "Changed model definitions")
        packets[key] = packet
        issued[key] = u["value"]
        record = r["value"]
        check(
            record["submission"] == {m: rows[key] for m, rows in sub.items()},
            "Mismatched vote",
        )
        decisions = {m: 3 - len(v["keep"]) for m, v in record["submission"].items()}
        check(
            decisions == {m: v["depth"] for m, v in record["ranks"].items()},
            "Rank mismatch",
        )
        records.append(record | truth[key] | {"id": key, "decisions": decisions})
    return Evidence(scores, records, issued, private, packets, outcomes)


def reconcile(result: dict, rows: list[dict], original: dict):
    """Independently tally scores and paired differences, including failed votes."""
    check(
        result["blocks"] == original["blocks"]
        and result["count"] == original["packets"],
        "Wrong denominator",
    )
    ids.exact(result["methods"], set(original["methods"]))
    y = np.array(["NCH".index(r["label"]) for r in rows])
    for name, arm in result["methods"].items():
        source = original["methods"][name]
        old = source["all"]
        check(
            arm["units"] == source["reward"]["total"]
            and arm["count"] == old["packets"],
            "Reward mismatch",
        )
        check(
            arm["false"]["k"] + old["inclusion"]["count"] == len(y),
            "Truth inclusion mismatch",
        )
        for here, there in (
            ("ban_power", "false_ban_power"),
            ("memory_power", "memory_power"),
            ("single", "singleton"),
            ("false_n", "wrongful_ban_challenge"),
        ):
            check(
                (arm[here]["k"], arm[here]["n"])
                == (old[there]["count"], old[there]["total"]),
                "Count mismatch",
            )
        selected = []
        for i, row in enumerate(rows):
            prob = row["submission"][name]["prob"]
            if prob is not None:
                selected.append(
                    sum((p - int(y[i] == j)) ** 2 for j, p in enumerate(prob))
                )
        check(len(selected) == old["issued"]["count"], "Wrong issued count")
        if selected:
            check(
                isclose(float(np.mean(selected)), old["brier_issued"], abs_tol=1e-12),
                "Probability score mismatch",
            )
    check(
        len(original["comparisons"])
        == len(result["methods"]) * (len(result["methods"]) - 1) // 2,
        "Missing pairs",
    )
    for comparison in original["comparisons"]:
        delta = [
            min(i, r["decisions"][comparison["right"]])
            - min(i, r["decisions"][comparison["left"]])
            for i, r in zip(y, rows, strict=True)
        ]
        check(
            isclose(
                float(np.mean(delta)), comparison["packet_mean_delta"], abs_tol=1e-12
            ),
            "Different paired comparison",
        )
