"""Post-selection analysis of sampled returns with an explicit measurement law."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts import controlled_recovery
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import figures, link, measurement, observe, panel, sources, training

PLAN = ids.PROJECT / "docs/PHASE_C_RECOVERY_MEASUREMENT_PLAN.md"


def clauses(scope: dict) -> list[tuple[str, str]]:
    """One experiment per required pair. Repeated citations add no samples."""
    return sorted(
        {
            (a["source"], a["target"])
            for a in scope["checks"]
            if a["kind"] == "adaptation" and a["role"] == "required"
        }
    )


@dataclass
class Case:
    packet: str
    source: str
    target: str
    sigma: float
    pairs: list[measurement.Pair]
    excluded: list[dict]
    data: training.Training

    @property
    def size(self) -> int:
        return sum(p.count for p in self.pairs) if self.sigma else 0

    @property
    def name(self) -> str:
        return ids.content_hash([self.packet, self.source, self.target])[:24]

    def old_count(self) -> int:
        """Repeat only the observed-data portion of the original recovery test."""
        t = self.data
        rows = t.rows
        if not t.measured.all():
            # No curve enters this check. Preserve the original clock safeguard.
            rows, _ = observe.visible(t, np.zeros((len(t.brief.y), len(t.measured))))
        if not rows:
            return 0
        return len(
            controlled_recovery.contrasts(t.brief, rows, self.source, self.target)
        )


def tasks(folder: Path, graded: dict) -> list[Case]:
    """Read public laws and design masks without checking observed directions."""
    out = []
    for key, g in sorted(graded.items()):
        for source, target in clauses(g["scope"]):
            raw = folder / key
            t = training.receive(raw)
            if target not in t.brief.y:
                raise ValueError("The response is not a measured target")
            law = read_seal(raw / "observation.json")
            sigma = measurement.noise(law, t.brief.keys[target])
            pairs, issues = measurement.matched(t, source)
            out.append(Case(key, source, target, sigma, pairs, issues, t))
    if len({c.name for c in out}) != len(out):
        raise ValueError("Repeated recovery assessment")
    return out


def reproduce(observed: list[int], fitted: list[int], missing: bool) -> dict:
    """Only evidence in both views can count as reproduced or contradicted."""
    agree = contradict = absent = 0
    for a, b in zip(observed, fitted, strict=True):
        if not a:
            absent += 1
        elif a == b:
            agree += 1
        else:
            contradict += 1
    return {
        "simulated_directions": fitted,
        "reproduced": agree,
        "contrary": contradict,
        "missing": absent,
        "all": not missing and agree > 0 and agree == len(observed),
    }


def evaluate(case: Case, g: dict, fits: dict, q: float) -> dict:
    """Apply one identical recorded-time contrast to all eligible simulations."""
    t = case.data
    name = t.brief.keys[case.target]
    ix = t.brief.task.names("targets").index(name)
    y = np.array([r["targets"][name] for r in t.rows])
    obs = [measurement.check(p, y, case.sigma, q) for p in case.pairs]
    signs = [o["established"] for o in obs]
    missing = any(e["reason"] == "no_control" for e in case.excluded)
    models = {}
    for key, model in sorted(g["models"].items()):
        curve = figures.fitted(t, fits[key])[:, ix, :]
        predicted = [
            measurement.check(p, curve, 0, 0)["established"] for p in case.pairs
        ]
        checks = model["cases"]["effects"]["checks"]
        previous = {
            (r["status"], r["basis"])
            for r in checks
            if r["kind"] == "adaptation"
            and r["source"] == case.source
            and r["target"] == case.target
            and r["role"] == "required"
        }
        if len(previous) != 1:
            raise ValueError("Unmatched prior recovery test")
        status, basis = previous.pop()
        models[key] = reproduce(signs, predicted, missing) | {
            "registered": status,
            "basis": basis,
            "other_open": sorted(
                {
                    r["kind"]
                    for r in checks
                    if r["status"] == "unresolved" and r["kind"] != "adaptation"
                }
            ),
        }
    selected = g["selection"]["effects"]["complete"]["scientific_first"]
    return {
        "packet": case.packet,
        "source": case.source,
        "target": case.target,
        "sigma": case.sigma,
        "count": case.size,
        "excluded": case.excluded,
        "old_pairs": case.old_count(),
        "observations": [asdict(p) | o for p, o in zip(case.pairs, obs, strict=True)],
        "eligible": models,
        "status": selected["status"],
        "choice": selected["choice"] and selected["choice"]["key"],
    }


def run(root: Path, base: Path, *, verify=False) -> dict:
    """The registered assessment is read-only. Cache this diagnostic separately."""
    suite = sources.assemble(root, base)
    graded, fits = panel.assessment(suite, link.ORIGINAL)
    cases = tasks(root / "packets", graded)
    n = sum(c.size for c in cases)
    q = measurement.critical(n)
    folder = root / "measurement"
    with _lock(folder):
        ticket = ids.write(
            folder / "plan.json",
            {
                "reader": link.ORIGINAL,
                "protocol": ids.sha(PLAN),
                "method": ids.sha(Path(__file__)),
                "bounds": ids.sha(Path(measurement.__file__)),
                "replay": ids.sha(Path(figures.__file__)),
                "matching": [
                    ids.sha(Path(m.__file__))
                    for m in (
                        controlled_recovery,
                        controlled_recovery.design,
                        controlled_recovery.signals,
                    )
                ],
                "roster": [c.name for c in cases],
                "conditions": len(graded),
                "comparisons": n,
                "q": q,
            },
        )[ids.DIGEST]
        results = []
        for c in cases:
            pin = ids.content_hash([ticket, c.name])

            def compute(case=c):
                return evaluate(case, graded[case.packet], fits[case.packet], q)

            if verify:
                ids.write(
                    folder / (c.name + ".json"),
                    {"plan": pin, "value": locks.plain(compute())},
                )
            results.append(locks.stage(folder, c.name, pin, compute))
        return ids.write(
            folder / "results.json",
            {"ticket": ticket, "comparisons": n, "q": q, "tasks": results},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", type=Path, default=Path("output"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    answer = run(args.root, args.base, verify=args.verify)
    print("Matched recovery", answer[ids.DIGEST], len(answer["tasks"]))
