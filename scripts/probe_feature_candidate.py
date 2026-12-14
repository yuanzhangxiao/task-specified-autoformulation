"""Challenge a deterministic catalog suggestion with the full coupled rollout."""

from __future__ import annotations

import argparse
import ast
import hashlib
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.staged_topology import content_hash
from scripts import recover_feature_refit as recovery
from scripts import run_feature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

ROOT = recovery.ROOT / "catalog"
SOURCE = "df6d72d2e48642b3b6ec4ed1de3cc6b0281ceec7f75ffc555f8a3e424a29abad"
GAIN = "featureSquare"


def insert_square(expression, target, source, params):
    """Extend one affine drive inside its existing floor. Reject ambiguous edits."""
    parser = RestrictedParser()
    parsed = parser.parse(expression, location=target)
    if GAIN in params or GAIN in parsed.symbols:
        raise ValueError("Parameter collision")
    candidates = []
    if (
        sum(isinstance(x, ast.Name) and x.id == source for x in ast.walk(parsed.tree))
        != 1
    ):
        raise ValueError("Expected exactly one supported drive term")
    for node in ast.walk(parsed.tree):
        if not (
            isinstance(node, ast.Call) and node.func.id == "max" and len(node.args) == 2
        ):
            continue
        # Descend only through sums and constant multipliers. A nested
        # function of the drive would have different semantics.
        pending = [node.args[1]]
        while pending:
            term = pending.pop()
            if isinstance(term, ast.BinOp):
                if isinstance(term.op, (ast.Add, ast.Sub)):
                    pending.extend([term.left, term.right])
                elif isinstance(term.op, ast.Mult) and isinstance(
                    term.left, ast.Constant
                ):
                    pending.append(term.right)
            if not (
                isinstance(term, ast.BinOp)
                and isinstance(term.op, ast.Mult)
                and isinstance(term.left, ast.Name)
                and term.left.id in params
            ):
                continue
            # The passive source is a memory or the constructor's standardized signal.
            match term.right:
                case ast.Name(name):
                    pass
                case ast.BinOp(
                    ast.BinOp(
                        ast.Name(name),
                        ast.Sub(),
                        ast.Constant() | ast.UnaryOp(ast.USub(), ast.Constant()),
                    ),
                    ast.Div(),
                    ast.Constant(scale),
                ) if scale > 0:
                    pass
                case _:
                    continue
            symbols = parser.parse(ast.unparse(term.right), location=target).symbols
            if name == source and symbols == {source}:
                candidates.append(term)
    if len(candidates) != 1:
        raise ValueError("Expected exactly one supported drive term")
    term = candidates[0]
    term.left = ast.BinOp(
        term.left,
        ast.Add(),
        ast.BinOp(ast.Name(GAIN, ast.Load()), ast.Mult(), deepcopy(term.right)),
    )
    return parser.parse(ast.unparse(parsed.tree), location=target).source


def child(case, action):
    """Build a nested control from a reviewed edit with zero initial coefficient."""
    (contract, item, rows), prior = case
    if action["action"] != "test_catalog_candidate":
        return None
    change = action["proposal"]
    name = change["source"]
    target = change["target"]
    new = deepcopy(item)
    spec = new["spec"]
    terms = spec["evidence"]["screen_by_target"][target]["terms"]
    if (
        change["family"] != "quadratic"
        or change["replace"] is not None
        or target != item["target"]
        or name not in terms
        or any(k.endswith("^2") for k in terms)
        or any(p["target"] == target for p in contract["required_paths"])
    ):
        raise ValueError("Unsupported catalog change")
    form = spec["formula"]
    eq = form["equations"]
    eq[target] = insert_square(eq[target], target, name, form["parameters"])
    form["parameters"][GAIN] = 0.0
    terms.append(name + "^2")
    spec["family"] += "-feature-square"
    new["preflight"] = checks.preflight(contract, spec, rows)
    new["support"] = pilot.pilot.source.runner.search.analyze_support(
        contract, spec, rows
    )
    if new["preflight"]["reasons"] or new["support"] != item["support"]:
        raise ValueError("Changed training eligibility")
    fit = prior["fit"] | {
        "parameters": prior["fit"]["parameters"] | {GAIN: 0.0},
        "formula_sha256": content_hash(form),
    }
    return (contract, new, rows), prior | {"fit": fit}


def _solve(case, params):
    model = pilot.problem(*case)
    first = model.solve(params | {GAIN: 0.0})
    if first["success"]:
        first = recovery._terminal(model, first)
        if first["terminal"] == first["parameters"]:
            return first
    second = recovery._continue(case, first, model.screen())
    return second | {"initial": first}


def _job(args):
    root, digest, label, case, params = args
    shot = checkpoint(
        root / "runs",
        label,
        content_hash([digest, label]),
        partial(_solve, case, params),
    )
    print(label, shot["stop"], shot["feature_mse"], flush=True)
    return label, content_hash(shot)


def _compare(case, derived, shots):
    # At zero new coefficient the parent is embedded in the child exactly.
    base = pilot.problem(*case)
    nested = pilot.problem(*derived)
    original = base.evaluate(np.zeros(len(base.names)))
    expanded = nested.evaluate(np.zeros(len(nested.names)))
    for old, new in zip(original, expanded, strict=True):
        np.testing.assert_allclose(new, old, rtol=1e-11, atol=1e-11)
    reports = recovery.assessment._assess(*derived, shots | {"sensitivity": {}}, {})[
        "replay"
    ]
    return {
        "replay": reports,
        "equation": derived[0][1]["spec"]["formula"]["equations"][
            derived[0][1]["target"]
        ],
        "decision": "candidate_for_review" if reports["supported"] else "retain_parent",
    }


def run(root: Path, workers: int):
    source = recovery.run(recovery.ROOT, workers)
    if source["artifact_sha256"] != SOURCE:
        raise ValueError("Different catalog suggestions")
    with _lock(root):
        cases = pilot.pilot.intake()
        weighted = sealed_read(pilot.pilot.ROOT / "search.json")
        if weighted["artifact_sha256"] != pilot.SEARCH:
            raise ValueError("Changed weight trial")
        edits = {
            k: child(case, source["results"][k]["feedback"])
            for k, case in cases.items()
        }
        edits = {k: v for k, v in edits.items() if v}
        plan = sealed_write(
            root / "plan.json",
            {
                "source": SOURCE,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "children": {k: content_hash(v) for k, v in edits.items()},
                "protocol": "feature-catalog-1",
            },
        )
        tasks = []
        for k, case in edits.items():
            slow = pilot.receipt(pilot.pilot.ROOT, weighted, f"{k}-slower-0.1")[
                "parameters"
            ]
            for start, x in zip(
                pilot.STARTS, (cases[k][1]["fit"]["parameters"], slow), strict=True
            ):
                tasks.append((root, plan["artifact_sha256"], f"{k}-{start}", case, x))
        with ProcessPoolExecutor(workers) as pool:
            runs = dict(pool.map(_job, tasks))
        frozen = sealed_write(
            root / "search.json", {"plan": plan["artifact_sha256"], "runs": runs}
        )
        results = {}
        for k, case in edits.items():
            shots = {s: pilot.receipt(root, frozen, f"{k}-{s}") for s in pilot.STARTS}
            results[k] = checkpoint(
                root / "review",
                k,
                content_hash([frozen, k]),
                partial(_compare, cases[k], case, shots),
            )
        return sealed_write(
            root / "summary.json",
            {"search": frozen["artifact_sha256"], "results": results},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    for k, r in summary["results"].items():
        print(
            k,
            r["decision"],
            [b["peak_times"] for b in r["replay"]["branches"].values()],
        )
    print(summary["artifact_sha256"])
