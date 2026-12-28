"""Independent numerical resolution of still-open repeat-count intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import archive, budget_study, decision, grid_study, report, simulation, study
from .geometry import Instrument

SHARDS = 32
DRAWS = 65536
SEED = 80_390_735
RISK = 0.001


def open_counts(item: dict) -> list[int]:
    """Exclude the already resolved upper endpoint and earlier failed counts."""
    lo, hi = item.get("outside_interval", [None, None])
    if lo is None:
        return []
    return [
        r
        for r in range(lo, hi or item["cap"] + 1)
        if str(r) in item["integration"]
        and item["integration"][str(r)]["lower"]
        < item["outside"]["goal"]
        <= item["integration"][str(r)]["upper"]
    ]


def _integrate(panel, prior, mean, rule, sd, seed: list[int], draws: int) -> int:
    """Fresh independent averages under the specified fixed mean."""
    rng = np.random.default_rng(seed)
    k = 0
    for step in range(0, draws, 2048):
        batch = min(draws - step, 2048)
        y = mean + sd * rng.standard_normal((batch, panel.n))
        k += int(decision.evaluate(panel, prior, y, sd, rule).robust_endorse.sum())
    return k


def _case(
    folder: Path,
    commitment: str,
    design: dict,
    clean: dict,
    audits: dict,
    repeats: int,
    count: int,
    questions: int,
    verify: bool,
) -> str:
    """Only repeat counts unresolved in the preceding numerical experiment."""
    config = simulation.Experiment()
    scale = clean["unit"]
    rule = config.rule(count, scale)
    sd = Instrument(scale * config.sd).effective(repeats)
    y = np.array(next(iter(audits.values()))["observations"][clean["sensor"]])
    subset = design["sampling"]["assessment"]["2"]["indices"]
    _, (panel, prior, _, mean) = study._check(
        design, audits, y, scale, subset, "refined", config, count
    )
    key = int(design[ids.DIGEST][:16], 16)
    scores = {}
    total = 0
    for ix in sorted(range(SHARDS), reverse=verify):
        seed = [SEED, key, repeats, ix]
        spec = {"question": commitment, "seed": seed, "n": DRAWS}
        name = f"batch_{ix:03d}"
        f = folder / (name + ".json")
        if f.exists() and not verify:
            item = ids.read(f, read_json(f)[ids.DIGEST])
            if any(spec[k] != item[k] for k in spec):
                raise ValueError("Different repeat-count experiment")
            hits = item["successes"]
            scores[name] = item[ids.DIGEST]
        else:
            hits = _integrate(panel, prior, mean, rule, sd, seed, DRAWS)
            scores[name] = record(folder, name, spec | {"successes": hits}, verify)
        total += hits
    n = DRAWS * SHARDS
    lo, hi = budget_study.interval(total, n, RISK / (2 * questions))
    label = (
        "below"
        if hi < config.power_goal
        else "reached"
        if lo >= config.power_goal
        else "open"
    )
    out = {
        "question": commitment,
        "repeats": repeats,
        "batches": scores,
        "n": n,
        "successes": total,
        "rate": total / n,
        "interval": [lo, hi],
        "label": label,
    }
    print(clean["sensor"], repeats, label, total / n, lo, hi, flush=True)
    return record(folder, "outcome", out, verify)


def run(source: Path, root: Path, verify: bool = False) -> str:
    archive.disjoint(source, root)
    pins = report.release()
    work = root / "replay"
    out = root / "integer-check"
    budgets = ids.read(work / "budgets.json", pins["BUDGETS"])
    opened = {}
    for case, tag in budgets["cases"].items():
        b = ids.read(work / "cases" / case / "budget/summary.json", tag)
        if c := open_counts(b):
            opened[case] = c
    spec = {
        "reference": pins["BUDGETS"],
        "counts": opened,
        "batches": SHARDS,
        "size": DRAWS,
        "seed": SEED,
        "error": RISK,
        "program": ids.sha(Path(__file__)),
        "binomial": ids.sha(Path(budget_study.__file__)),
    }
    questions = sum(map(len, opened.values()))
    with _lock(out):
        commitment = record(out, "plan", spec, verify)
        checked = {}
        for case, _, _, design, details in grid_study.records(
            source, work, pins["RESULTS"], reverse=verify
        ):
            if case in opened:
                _, clean, audits, _ = details
                for r in sorted(opened[case], reverse=verify):
                    name = f"{case}_{r:03d}"
                    checked[name] = _case(
                        out / name,
                        commitment,
                        design,
                        clean,
                        audits,
                        r,
                        len(budgets["cases"]),
                        questions,
                        verify,
                    )
        if len(checked) != questions:
            raise ValueError("Missing integration output")
        return record(out, "manifest", {"plan": commitment, "checks": checked}, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
