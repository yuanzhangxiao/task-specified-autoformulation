"""Avoid exact whole-dictionary projections that provably cannot learn a clause.

An exploratory follow-up to the registered comparison. Verified outcomes are
compared with saved decisions. No forecast or deployment imports this module.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash

from . import locks, minimax, search, separation_study, span, span_study, timing


def unnecessary(data: minimax.Matrix) -> bool:
    """All deletion errors are at most the error of the zero-gain predictor."""
    limit = float(data.limit)
    # Strictly less after correctly rounded binary64 subtraction implies
    # strictly less before rounding. Check borderline values exactly.
    if all(
        abs(float(a) - float(b)) < limit
        for a, b in zip(data.measured, data.starts, strict=True)
    ):
        return True
    remaining = len(data.measured) * minimax.number(limit) ** 2
    for i in range(len(data.measured)):
        remaining -= data.delta(i) ** 2
        if remaining < 0:
            return False
    return True


def solve(problem: search.Problem, data: minimax.Matrix, **kwargs):
    """Skip only the extra projection. Public checks and fitting still run."""
    skip = unnecessary(data)
    call = minimax.solve if skip else span.solve
    models, proof = call(problem, data, **kwargs)
    return models, proof | {"skipped_projection": skip}


def _compare(regime: str, i: int, reverse: bool):
    """Only the previous very weak response stress is revisited for timing."""
    p, d = separation_study.generate(regime, i)
    d = minimax.Matrix(
        d.columns, d.measured * span_study.GROUPS["negligible"][2], d.starts, d.limit
    )
    methods = {"always": span.solve, "skip": solve, "sparse": minimax.solve}
    output = {}
    times = {}
    for name in list(methods)[::-1] if reverse else methods:
        (models, proof), times[name] = timing._clock(
            methods[name], p, d, **span_study.POLICY
        )
        if name == "skip":
            skip = proof.pop("skipped_projection")
        if name == "always":
            necessary = proof.pop("projection")["necessary"]
        else:
            proof.pop("projection", None)
        output[name] = (models, proof)
    if skip and necessary:
        raise ArithmeticError("Missed a nonempty constraint")
    if output["always"] != output["skip"]:
        raise ArithmeticError("Changed projection result")
    return {"times": times, "skipped": skip}


def run(root: Path):
    """Preserve the original measured run on a restart."""

    def code():
        return {"gate": locks.revision("span_gate"), "arm": span_study.identity()}

    with _lock(root):
        policy = code()
        begin, end, factor = span_study.GROUPS["negligible"]
        plan = locks.pin(root, {"indices": [begin, end], "factor": factor}, policy)
        _compare("paired", 0, False)
        out = {}
        for regime in separation_study.REGIMES:
            runs = []
            for trial in range(timing.TRIALS):
                rows = []
                for i in range(begin, end):
                    tag = f"{regime}-{trial}-{i}"
                    rows.append(
                        locks.stage(
                            root,
                            tag,
                            content_hash([plan, tag]),
                            lambda r=regime, j=i, t=trial: _compare(
                                r, j, (t + j) % 2 == 1
                            ),
                        )
                    )
                runs.append(rows)
            decisions = [[x["skipped"] for x in trial] for trial in runs]
            if any(r != decisions[0] for r in decisions):
                raise ArithmeticError("Changed shortcut")
            out[regime] = {
                "instances": end - begin,
                "skipped": sum(decisions[0]),
                "seconds": timing.aggregate([[x["times"] for x in t] for t in runs]),
            }
        if policy != code():
            raise ValueError("Changed software")
        return sealed_write(root / "summary.json", {"plan": plan, "groups": out})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(run(cli.parse_args().root))
