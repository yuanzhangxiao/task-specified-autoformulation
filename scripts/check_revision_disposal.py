"""Recheck the two prior infeasible stops without using a matched comparator."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research import revision_search as rs
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-revision-fitting-20261212/disposal")
NAMES = ("t2-easy-B-11", "t2-easy-B-12")


class OffsetControl(rs.ResponseObjective):
    """Reuse only the sampled offset constraint on unchanged parent equations."""

    def __init__(self, engine: rs.Search):
        self.engine = engine
        self.pooled = rs.weights(engine.rows, engine.names, [], [])
        self.low = np.full(len(engine.keys), -np.inf)
        self.high = -self.low
        self.adjust = []
        self.pairs = []
        self.size = engine.obs.size
        if "revision" in engine.spec:
            raise ValueError("Expected an unrevised control")
        # There are no newly added coefficients to exclude from the proof.
        proof_spec = engine.spec | {"revision": {"free": []}}
        for name, aux in engine.spec["evidence"]["offsets"].items():
            proof = rs.intercept(proof_spec, name)
            if not proof:
                raise ValueError("No exclusive intercept")
            key, slope = proof
            floor = np.maximum(
                0, np.concatenate([r.auxiliaries[aux] for r in engine.rows])
            )
            self.adjust.append(
                (engine.names.index(name), engine.keys.index(key), slope, floor)
            )
        if not self.adjust:
            raise ValueError("Expected constrained output")

    def residual(self, errors: np.ndarray, protect: bool) -> np.ndarray:
        if protect:
            raise ValueError("No fitting comparator")
        return super().residual(errors, False)


def _compare(contract: dict, spec: dict, train: list[dict], calls: int) -> dict:
    support = analyze_support(contract, spec, train)
    if (
        support["missing_inputs"]
        or support["missing"]
        or checks.preflight(contract, spec, train)["reasons"]
    ):
        raise ValueError("Control preflight failed")
    e = rs.Search(contract, spec, train, support, seed=100)
    obj = OffsetControl(e)
    result = {}
    for policy in ("pooled", "constrained"):
        runs = rs.search(obj, policy, calls)
        choices = []
        for idx, shots in enumerate(runs):
            for stage, point in enumerate(shots):
                if point["parameters"] is None:
                    continue
                checked = e.replay(point)
                if checked:
                    fit, replay = checked
                    loss = obj.loss(replay["curves"], False)
                    audit = checks.training_checks(contract, spec, fit, train)
                    used = audit["features"]["external_inputs_by_target"]
                    if set(contract["required_inputs"]).difference(*used.values()):
                        audit["reasons"].append("unused forcing")
                    choices.append(
                        (bool(audit["reasons"]), loss, idx, stage, fit, audit)
                    )
            endpoint = shots[-1].get("terminal")
            if endpoint:
                fit = {"parameters": endpoint["parameters"], "scales": e.scales}
                replay = checks.replay(spec, fit, train, "train", contract)
                endpoint["component_min"] = replay["features"].get("min_component_4")
        arm = {
            "runs": runs,
            "retained": None,
            "calls": sum(x["calls"] for s in runs for x in s),
        }
        if choices:
            _, loss, i, j, fit, audit = min(choices, key=lambda x: x[:4])
            arm["retained"] = {
                "start": i,
                "stage": j,
                "loss": loss,
                "fit": fit,
                "audit": audit,
            }
        result[policy] = arm
    return result


def run(root: Path = ROOT) -> dict:
    """Repeat the existing two-start allowance with independent sealed receipts."""
    with _lock(root):
        setup, panels, tasks = pilot.inputs(pilot.PANELS)
        packet = panels["t2-easy-B"]
        task = packet["task"]
        rows = [r for r in tasks[task] if r["trajectory_id"] in packet["fit_ids"]]
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "offset-control-1",
                "seed": 100,
                "calls": 2000,
                "controls": list(NAMES),
                "setup": content_hash(setup),
                "sources": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(rs.__file__))
                },
            },
        )
        items = {c["id"]: c for c in packet["candidates"]}
        results = {}
        for name in NAMES:
            results[name] = checkpoint(
                root,
                name,
                content_hash([plan, name]),
                partial(
                    _compare,
                    setup["contracts"][task],
                    items[name]["spec"],
                    rows,
                    plan["calls"],
                ),
            )
            print(name, flush=True)
        return sealed_write(
            root / "summary.json", {"plan": plan["artifact_sha256"], "results": results}
        )


if __name__ == "__main__":
    print(run()["artifact_sha256"])
