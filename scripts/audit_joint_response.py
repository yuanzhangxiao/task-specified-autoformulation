"""Training-only restricted refits of the two locked T2-easy parent graphs.

No candidate is promoted from this diagnostic. The search sees all and only
the original full-training events. Each arm freezes the other coefficients.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain, run_joint_rehearsal
from scripts.run_public_cstr_discovery import checkpoint

STEPS = 4
BUDGET = 120
RESERVE = 1e-4


def _summands(node: ast.expr) -> Iterator[ast.expr]:
    """Only flatten sums. Do not infer sign through negatives or nonlinearities."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        yield from _summands(node.left)
        yield from _summands(node.right)
    else:
        yield node


def _driver(node: ast.expr) -> str | None:
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and isinstance(node.right, ast.Constant)
        and node.right.value == 0
    ):
        node = node.left
    return node.id if isinstance(node, ast.Name) else None


def _orientation(directions: list) -> dict[tuple[str, str], int]:
    """Project reviewed local output rules onto unambiguous endpoint pairs."""
    signs = {}
    for rule in directions:
        # The low-level diagnostic also accepts an already projected triple.
        if rule.keys() != {"driver", "target", "expected_sign"}:
            if rule.get("kind") != "causal_response" or rule.get("readout") != "output":
                continue
            basis = rule.get("sign_basis")
            if (
                not isinstance(basis, str)
                or not basis.strip()
                or rule.get("source") != rule.get("driver")
                or rule.get("identification_limit")
            ):
                raise ValueError("Unverified local direction")
        pair = rule["driver"], rule["target"]
        sign = rule.get("expected_sign")
        if type(sign) is not int or sign not in (-1, 1) or pair in signs:
            raise ValueError("Ambiguous local direction")
        signs[pair] = sign
    return signs


def coordinates(formula: dict, driver: str, target: str, directions: list) -> dict:
    """Recognize single-use gains, plus an optional log rate on the target."""
    trees = {
        (kind, name): RestrictedParser().parse(text, location=name).tree.body
        for kind in ("equations", "initializers")
        for name, text in formula[kind].items()
    }
    counts = Counter(
        n.id
        for tree in trees.values()
        for n in ast.walk(tree)
        if isinstance(n, ast.Name)
    )
    parameters = formula["parameters"]

    def single(node):
        return (
            isinstance(node, ast.Name)
            and node.id in parameters
            and counts[node.id] == 1
        )

    signs = _orientation(directions)
    gains, oriented, rates = [], {}, []
    for (kind, name), tree in trees.items():
        if kind != "equations":
            continue
        uses = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
        for term in _summands(tree):
            if not isinstance(term, ast.BinOp) or not isinstance(term.op, ast.Mult):
                continue
            lhs, rhs = term.left, term.right
            if single(lhs):
                source = _driver(rhs)
                if source == driver:
                    gains.append(lhs.id)
                if (source, name) in signs:
                    if uses[source] != 1:
                        raise ValueError("Ambiguous local direction")
                    oriented[lhs.id] = signs[source, name]
            # exp(rate) / scale * (setpoint - target)
            if (
                name == target
                and isinstance(lhs, ast.BinOp)
                and isinstance(lhs.op, ast.Div)
                and isinstance(lhs.right, ast.Constant)
                and lhs.right.value > 0
                and isinstance(lhs.left, ast.Call)
                and isinstance(lhs.left.func, ast.Name)
                and lhs.left.func.id == "exp"
                and len(lhs.left.args) == 1
                and single(lhs.left.args[0])
                and isinstance(rhs, ast.BinOp)
                and isinstance(rhs.op, ast.Sub)
                and isinstance(rhs.right, ast.Name)
                and rhs.right.id == target
            ):
                rates.append(lhs.left.args[0].id)
    if not gains or set(gains).intersection(oriented):
        raise ValueError("Need independently movable input gains without a fixed sign")
    return {"gains": sorted(gains), "orientation": oriented, "rates": sorted(rates)}


def _required(report: dict) -> dict:
    pairs = [p for p in report["contrasts"]["pairs"] if p["mandatory"]]
    if len(pairs) != 1 or not pairs[0]["informative"]:
        raise ValueError("Expected one informative required comparison")
    return pairs[0]


def _response(pair: dict, curves: list[dict]) -> dict:
    """Measure the signed prediction at the observed peak and its own extremum."""
    by_id = {c["trajectory_id"]: c for c in curves}
    on, off = by_id[pair["on"]], by_id[pair["off"]]
    k, start = pair["target"], pair["start"]
    diff = np.subtract(on["predicted"][k], off["predicted"][k])
    peak = start + int(np.argmax(abs(diff[start:])))
    return pair | {
        "relative_rmse": pair["rmse"] / pair["rms"],
        "predicted_extremum": float(diff[peak]),
        "predicted_extremum_time": on["time"][peak],
    }


def _review(engine, params: dict, reference: dict | None = None) -> dict:
    point = {"parameters": params}
    result = engine.replay(point)
    if result is None:
        return {"violations": point["replay_reasons"]}
    fit, replay = result
    report = fitting._describe(engine, fit, replay)
    return {
        "report": report,
        "violations": fit_protection.violations(reference, report) if reference else [],
        "response": _response(_required(report), replay["curves"]),
        "curve_hashes": {
            r["trajectory_id"]: content_hash(r["predicted"]) for r in replay["curves"]
        },
    }


def _anchor(params: dict, seed: dict, orientation: dict) -> dict:
    """Change only local direction failures, using the signed seed magnitude."""
    result = params.copy()
    for name, sign in orientation.items():
        if sign * params[name] <= 0:
            if seed[name] == 0:
                raise ValueError("No nonzero seed for sign control")
            result[name] = sign * abs(seed[name])
    return result


def _start(
    engine, base: dict, anchor: dict, active: list, start: dict, rare: list
) -> dict:
    """Fit with the original loss. Leave a small interior replay margin."""
    engine.free = np.array([k in active for k in engine.keys])
    engine.start = engine.vector(anchor)
    local = base | {"fit": base["fit"] | {"parameters": anchor}}
    search = fit_protection.ProtectedSearch(engine, local, rare, BUDGET)
    # Constrain varying per-target event budgets a little more tightly inside
    # the optimizer only. Never tighten the immovable worst event below baseline.
    caps = search.caps[: len(engine.rows) * len(engine.names)]
    before = np.array(
        [
            base["events"][row.trajectory_id][n]
            for n in engine.names
            for row in engine.rows
        ]
    )
    caps -= RESERVE * np.maximum(caps - before, 0)
    return search.run(start)


def _compare(shot: dict, checks: list[dict], index: int) -> dict:
    """Use terminal agreement only on independently replayed protected points."""
    fine = checks[-1]
    result = {
        "start": index,
        "terminal_matches": shot["terminal_matches"],
        "violations": sorted({x for check in checks for x in check["violations"]}),
        "objective": shot["feature_mse"],
    }
    if all("report" in check for check in checks):
        result.update(report=fine["report"], training_nmse=fine["report"]["nmse"])
    return result


def _parent(source: Path, root: Path, index: int, pin: str) -> dict:
    c, train, spec, original, retry = audit_joint_domain.load_parent(
        source, "t2-easy", index
    )
    support = original["support"]
    engine = fitting._Engine(c, spec, train, support, original["seed"])
    fine = fitting._Engine(c, spec, train, support, original["seed"])
    engine.set_resolution(STEPS)
    fine.set_resolution(STEPS * 2)
    params = original["fit"]["parameters"]
    engines = (engine, fine)
    refs = [_review(e, params) for e in engines]
    pair = refs[0]["response"]
    block = coordinates(
        spec["formula"], pair["driver"], pair["target"], c["directions"]
    )
    changed = set(block["orientation"]).union(block["gains"], block["rates"])
    if changed.intersection(support["fixed"]):
        raise ValueError("Would change an unsupported parameter")
    anchor = _anchor(params, spec["formula"]["parameters"], block["orientation"])

    def reviews(point):
        return [
            _review(e, point, r["report"]) for e, r in zip(engines, refs, strict=True)
        ]

    controls = reviews(anchor)
    if any(not r.get("report") or r["violations"] for r in controls):
        raise ValueError("Sign control failed replay or harmed protected events")
    unexposed = [
        r["trajectory_id"] for r in train if not np.any(r["inputs"][pair["driver"]])
    ]
    if set(unexposed) != {r["trajectory_id"] for r in train} - {pair["on"]}:
        raise ValueError("Expected one nonzero input event")
    history = {
        phase: [
            {
                k: a.get(k)
                for k in ("stage", "start", "steps", "stop", "terminal_matches")
            }
            | {
                "oriented_parameters": {
                    k: a["parameters"][k] for k in block["orientation"]
                }
                if a.get("parameters")
                else None
            }
            for a in run["attempts"]
        ]
        for phase, run in (("original", original), ("retry", retry))
    }
    arms = {"gains": block["gains"]}
    if block["rates"]:
        arms["with_rate"] = block["gains"] + block["rates"]
    comparisons = {}
    for name, active in arms.items():
        starts = [anchor, anchor | dict.fromkeys(block["gains"], 0.0)]
        if starts[0] == starts[1]:
            raise ValueError("Coincident starts")
        rows = []
        for i, start in enumerate(starts):
            print(f"p{index:02d} {name} start {i}", flush=True)
            key = content_hash([pin, index, active, start, original["input_sha256"]])
            shot = checkpoint(
                root,
                f"p{index:02d}-{name}-{i}",
                key,
                partial(
                    _start,
                    engine,
                    refs[0]["report"],
                    anchor,
                    active,
                    start,
                    support["rare_events"],
                ),
            )
            checks = (
                reviews(shot["parameters"])
                if shot["parameters"]
                else [{"violations": ["no feasible point"]}]
            )
            if name == "gains" and shot["parameters"]:
                for control, trial in zip(controls, checks, strict=True):
                    if "report" in trial and any(
                        trial["curve_hashes"][k] != control["curve_hashes"][k]
                        for k in unexposed
                    ):
                        raise ValueError("Unexpected change on zero-driver event")
            rows.append({"shot": shot, "initial": start, "replays": checks})
        agreement = fitting._agreement(
            [_compare(r["shot"], r["replays"], i) for i, r in enumerate(rows)], 2
        )
        comparisons[name] = {
            "active": active,
            "starts": rows,
            "restricted_agreement": agreement,
        }
    return {
        "history": history,
        "coordinates": block,
        "baseline": refs,
        "orientation_control": controls,
        "arms": comparisons,
    }


def run(source: Path, root: Path) -> dict:
    """Write a separate development diagnostic with resumable two-start fits."""
    if source.resolve() in (root.resolve(), *root.resolve().parents):
        raise ValueError("Keep diagnostic output outside the rehearsal")
    if (
        sealed_read(source / "plan.json")["implementation"]
        != run_joint_rehearsal.engine._identity()
    ):
        raise ValueError("Rehearsal implementation changed")
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "joint-restricted-response-1",
                "training_only": True,
                "source": sealed_read(source / "completed.json")["artifact_sha256"],
                "code": content_hash(
                    [
                        Path(p).read_text()
                        for p in (__file__, audit_joint_domain.__file__)
                    ]
                ),
                "budget_per_start": BUDGET,
                "substeps": [STEPS, 2 * STEPS],
                "reserve": RESERVE,
                "starts": ["sign control", "sign control with zero input gains"],
            },
        )
        key = plan["artifact_sha256"]
        return sealed_write(
            root / "response.json",
            {
                "plan": key,
                "promotion_allowed": False,
                "parents": {
                    f"p{i:02d}": _parent(source, root, i, key) for i in range(2)
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=run_joint_rehearsal.ROOT)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source, args.root)
    print(
        json.dumps(
            {
                "sha256": result["artifact_sha256"],
                "output": str(args.root / "response.json"),
            }
        )
    )
