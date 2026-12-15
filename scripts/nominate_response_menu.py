"""Generate nested response candidates from training evidence without fitting them."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import response_menu as menu
from autoformalism.research.recovery_peak_timing import timing
from autoformalism.staged_topology import content_hash
from scripts import run_double_peak as f
from scripts.assess_phase_separation import ROOT as diagnostics
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-training-response-menu-20261214")


def evidence(case: tuple, curves: dict) -> dict:
    """Only single-pulse events qualify. Replay every training event for nesting."""
    (contract, item, rows), prior = case
    if (
        list(curves) != prior["fit_ids"]
        or len(curves) != 12
        or not all(key.startswith("train_") for key in curves)
    ):
        raise ValueError("Different fitting panel")
    before = timing(rows, list(curves.values()))
    if before != prior["branches"][0]["timing"]:
        raise ValueError("Different parent timing")
    records = []
    for key, event in before["events"].items():
        if not event["group_id"]:
            continue
        (pulse,) = event["meal_events"]
        onset = event["meal_onset_min"]
        c = curves[key]
        if not np.allclose(np.diff(c["time"]), 1):
            raise ValueError("Expected minute samples")
        start = list(c["time"]).index(onset)
        records.append(
            menu.witness(
                key,
                event["meal_g"],
                pulse["end_min"] - onset,
                c["observed"]["I"][start:],
                c["predicted"]["I"][start:],
                c["predicted"]["Gp"][start:],
            )
        )
    phase = sealed_read(diagnostics / "summary.json")
    if phase["artifact_sha256"] != f.PHASE:
        raise ValueError("Unverified phase evidence")
    feedback = phase["models"][f.original.KEY]["feedback"]
    return menu.nominate(
        records,
        memory=any(
            x["action"] == "probe_existing_memory_interaction"
            for x in feedback.values()
        ),
        settled=prior["feedback"]["stable"]
        and len(prior["branches"]) == 2
        and all(b["passed"] for b in prior["branches"]),
        available={"Gt", "Gp", "autoM0"} <= set(item["spec"]["graph"]["sources"]["I"])
        and f.dp.MEAL in contract["external_inputs"],
    )


def materialize(case: tuple, curves: dict, option: dict) -> dict:
    """Check nesting at zero added gain across all outputs and all fitting rows."""
    child = menu.child(case, option)
    diff = f.parent.nested(f.setup(child), list(curves.values()))
    return {
        "option": option,
        "max_abs_change": diff,
        "spec": child[0][1]["spec"],
        "parameters": child[1]["fit"]["parameters"],
    }


def run(root: Path) -> dict:
    """Freeze the parent and each derived candidate before any optimization."""
    with _lock(root):
        case, _ = f.intake()
        code = f.identity() | {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(menu.__file__))
        }
        plan = sealed_write(
            root / "plan.json",
            {
                "code": code,
                "case": content_hash(case),
                "phase_evidence": f.PHASE,
                "fit_ids": case[1]["fit_ids"],
                "scope": "Training only. Exploratory hypotheses, no model selection.",
            },
        )
        curves = f.original._curves(case, case[1]["fit"]["parameters"])
        identity = plan["artifact_sha256"]
        result = checkpoint(
            root / "stages", "evidence", identity, partial(evidence, case, curves)
        )
        checks = {}
        for option in result["menu"]:
            label = option["family"] + "-" + option["kind"]
            candidate = checkpoint(
                root / "candidates",
                label,
                content_hash([identity, option]),
                partial(materialize, case, curves, option),
            )
            checks[label] = {
                "digest": content_hash(candidate),
                "max_abs_change": candidate["max_abs_change"],
            }
        return sealed_write(
            root / "summary.json",
            {"plan": identity, "evidence": result, "checks": checks},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    out = run(parser.parse_args().root)
    print(out["artifact_sha256"], out["evidence"]["reason"], len(out["checks"]))
