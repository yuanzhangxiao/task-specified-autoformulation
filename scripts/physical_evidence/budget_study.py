"""Fixed-number analytic certificates plus controlled numerical integration."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import betaincinv

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import archive, assurance, decision, grid_study, simulation, study
from .geometry import Instrument, Policy

CAP = 128
TRIALS = (4096, 32768, 262144)
SEED = 7384958


def interval(k: int, n: int, tail: float) -> list[float]:
    if not 0 <= k <= n or not 0 < tail < 0.5:
        raise ValueError("Invalid binomial interval")
    return [
        0.0 if k == 0 else float(betaincinv(k, n - k + 1, tail)),
        1.0 if k == n else float(1 - betaincinv(n - k, k + 1, tail)),
    ]


def _batch(
    folder: Path,
    commitment: str,
    args: tuple,
    rule: Policy,
    device: Instrument,
    seed_key: int,
    repeats: int,
    mode: str,
    count: int,
    verify: bool,
) -> dict:
    """Independent simulation streams, with no reuse of the initial experiment."""
    path = f"{mode}_{repeats:03d}"
    file = folder / f"{path}.json"
    expected = {"question": commitment, "repeats": repeats, "criterion": mode}
    if file.exists() and not verify:
        previous = ids.read(file, read_json(file)[ids.DIGEST])
        if any(previous[k] != v for k, v in expected.items()):
            raise ValueError("Changed numerical integration")
        return previous
    panel, prior, _, truth = args
    robust = mode == "outside"
    seed = [SEED, seed_key, repeats, int(robust)]
    sd = device.effective(repeats)
    rng = np.random.default_rng(seed)
    tail = 0.01 / (2 * len(TRIALS) * CAP * count) if robust else 0.025
    sizes = TRIALS if robust else (32768,)
    rows = []
    k = 0
    n = 0
    for trials in sizes:
        while n < trials:
            amount = min(2048, trials - n)
            y = truth + sd * rng.normal(size=(amount, panel.n))
            b = decision.evaluate(panel, prior, y, sd, rule)
            k += int(np.sum(b.robust_endorse if robust else b.endorse))
            n += amount
        lo, hi = interval(k, n, tail)
        rows.append({"n": n, "k": k, "rate": k / n, "lower": lo, "upper": hi})
        if lo >= 0.90 or hi < 0.90:
            break
    payload = expected | {"looks": rows, "seed": seed, "tail": tail, **rows[-1]}
    return payload | {ids.DIGEST: record(folder, path, payload, verify)}


def compute(
    folder: Path,
    d: dict,
    audits: dict,
    clean: dict,
    config: simulation.Experiment,
    count: int,
    header: dict,
    verify: bool,
) -> dict:
    sensor = clean["sensor"]
    y = np.asarray(next(iter(audits.values()))["observations"][sensor], float)
    s = clean["unit"]
    rule = config.rule(count, s)
    main = replace(rule, contamination=0)
    device = Instrument(config.sd * s)
    answers = {}
    for k, subset in sorted(d["sampling"]["assessment"].items(), reverse=verify):
        if "normalized_rms" not in clean["panels"][k].get("refined", {}):
            continue
        _, pack = study._check(
            d, audits, y, s, subset["indices"], "refined", config, count
        )
        p, prior, anticipated, truth = pack
        if p.blockage:
            continue
        answers[k] = {
            name: assurance.bracket(p, prior, mu, device, main, config.power_goal, CAP)
            for name, mu in (("anticipated", anticipated), ("conditional", truth))
        }
        if k == "2":
            chosen = pack
    panel, prior, _, truth = chosen
    robust = assurance.bracket(
        panel, prior, truth, device, rule, config.power_goal, CAP
    )
    question = header | {
        "clean": clean[ids.DIGEST],
        "panels": answers,
        "outside": robust,
    }
    tag = record(folder, "brackets", question, verify)
    seed_key = int(ids.content_hash(d["groups"])[:16], 16)
    target = answers["2"]["conditional"]["first_sufficient"]
    fresh = {}
    if target:
        for r in sorted({target, max(1, target - 1)}, reverse=verify):
            fresh[str(r)] = _batch(
                folder, tag, chosen, main, device, seed_key, r, "fresh", count, verify
            )
    lo = robust["first_possible"]
    hi = robust["first_sufficient"]
    integrated = {}
    if lo is not None:
        for r in range(lo, (hi or CAP) + 1):
            row = _batch(
                folder, tag, chosen, rule, device, seed_key, r, "outside", count, verify
            )
            integrated[str(r)] = row
            if row["lower"] >= config.power_goal:
                hi = r
                break
        # Intersect the analytic bracket with the simultaneous intervals.
        for r in sorted(map(int, integrated)):
            if integrated[str(r)]["upper"] < config.power_goal:
                lo = r + 1
            else:
                break
        if hi is not None and hi < lo:
            raise ArithmeticError("Analytic and Monte Carlo bounds disagree")
    return question | {
        "fresh": fresh,
        "integration": integrated,
        "outside_interval": [lo, hi],
    }


def run(source: Path, dest: Path, pin: str, *, verify: bool = False) -> str:
    archive.disjoint(source, dest)
    program = simulation.Experiment()
    count = len(ids.read(dest / "results.json", pin)["cases"])
    with _lock(dest):
        hdr = {
            "assessment": pin,
            "method": {
                Path(p).name: ids.sha(Path(p))
                for p in (__file__, assurance.__file__, grid_study.__file__)
            },
            "seed": SEED,
            "cap": CAP,
        }
        manifest = {}
        for case, _, r, d, details in grid_study.records(
            source, dest, pin, reverse=verify
        ):
            folder = dest / "cases" / case / "budget"
            data = hdr | {"status": r["status"]}
            if details:
                _, clean, audits, _ = details
                data = compute(folder, d, audits, clean, program, count, hdr, verify)
                print(
                    case,
                    data["panels"]["2"]["conditional"]["first_sufficient"],
                    data["outside_interval"],
                    flush=True,
                )
            manifest[case] = record(folder, "summary", data, verify)
        return record(dest, "budgets", hdr | {"cases": manifest}, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
