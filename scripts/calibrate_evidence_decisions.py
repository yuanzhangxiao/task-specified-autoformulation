"""Develop, certify, and audit computation policies on independent simulated ODEs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.search import certified_policy_choice, evidence_decisions
from autoformalism.search.certified_policy_choice import (
    PolicyOutcome,
    TaskOutcomes,
    certify_policy,
)
from autoformalism.search.evidence_decisions import Action, DecisionProblem, Scenario
from autoformalism.staged_topology import content_hash
from scripts import decision_calibration_tasks as tasks
from scripts.construction_functions import file_hash

ROOT = (
    Path(__file__).resolve().parents[1]
    / "output/decision-guarantees-20261129/synthetic"
)
FAMILIES = ("simple", "extended")
POLICIES = ("screen_then_fit", "pooled_dp", "conditional_dp")
# A qualification scan is one unit. Fitting reserves one scan and 48 trial coefficients.
CHECK, FIT = 1, 49
PRICES = (0.05, 0.10)
DESIGN_PRICE = sum(PRICES) / 2
BUDGET = 2 * (CHECK + FIT)
ACTIONS = tuple(
    Action(f"{kind}_{family}", kind, family, cost)
    for family in FAMILIES
    for kind, cost in (("check", CHECK), ("fit", FIT))
)
MENU = {action.name: action for action in ACTIONS}
COUNTS = {"development": 1024, "calibration": 8192, "audit": 1024}
BATCH = 128
MASTER_SEED = 20261129
BINS = {"failed": 1.0, "0": 0.0005, "1": 0.0155, "2": 0.115, "3": 0.60}


def capped_loss(candidate: dict) -> float:
    """Use capped forecast NMSE for a qualified fit and unit loss for failure."""
    if candidate["fit"] == "failed":
        return 1.0
    return min(float(candidate["loss"]), 1.0)


def observed(task: dict) -> dict:
    """Expose the task design, action outcomes and model-selection scores."""
    return {
        "context": task["context"],
        "fits": {
            f: {k: task["fits"][f][k] for k in ("check", "fit", "selection")}
            for f in FAMILIES
        },
    }


def learn(development: list[dict]) -> DecisionProblem:
    """Estimate joint outcome probabilities and conditional risk from separate tasks."""
    if not development:
        raise ValueError(
            "Need at least one development task in every registered stratum"
        )
    labels = tuple(BINS)
    patterns = list(product(labels, repeat=2))
    counts = Counter()
    sums = defaultdict(lambda: [0.0, 0.0])
    for task in development:
        row = task["fits"]
        pattern = tuple(row[f]["fit"] for f in FAMILIES)
        for i, f in enumerate(FAMILIES):
            if (row[f]["fit"] == "failed") != (row[f]["check"] == "reject"):
                raise ValueError(
                    "This generator has a feasible constrained fit for every open check"
                )
            sums[pattern][i] += capped_loss(row[f])
        counts[pattern] += 1
    worlds = []
    pseudo = 1 / len(patterns)
    for pattern in patterns:
        weight = counts[pattern] + pseudo
        outcomes, risks = {}, {}
        for i, f in enumerate(FAMILIES):
            label = pattern[i]
            outcomes[f"check_{f}"] = "reject" if label == "failed" else "open"
            outcomes[f"fit_{f}"] = label
            risks[f] = (sums[pattern][i] + pseudo * BINS[label]) / weight
        worlds.append(Scenario(weight, outcomes, risks))
    return DecisionProblem(
        ACTIONS,
        worlds,
        budget=BUDGET,
        abstention_loss=1.0,
        cost_per_unit=DESIGN_PRICE / FIT,
    )


class Policies:
    """Select actions using the public stratum and paid observations."""

    def __init__(self, development: list[dict]):
        self.problems = {"all": learn(development)}
        for context in ("wide", "narrow"):
            self.problems[context] = learn(
                [r for r in development if r["context"] == context]
            )
        # Keep this memoization local to one policy development exercise.
        self.next = cache(self._next)

    def _next(self, context: str, history: tuple):
        answer = self.problems[context].decide(dict(history))
        return answer.action, answer.model

    def choose(self, name: str, evidence: dict) -> dict:
        rows = evidence["fits"]
        if name == "screen_then_fit":
            trace = [f"check_{f}" for f in FAMILIES]
            usable = []
            for f in FAMILIES:
                if rows[f]["check"] == "open":
                    trace.append(f"fit_{f}")
                    if rows[f]["fit"] != "failed":
                        usable.append(f)
            selected = min(usable, key=lambda f: rows[f]["selection"], default=None)
            return {"actions": trace, "model": selected}
        if name not in POLICIES[1:]:
            raise ValueError(f"Unknown policy {name}")
        context = evidence["context"] if name == "conditional_dp" else "all"
        history = {}
        while True:
            action, model = self.next(context, tuple(sorted(history.items())))
            if action is None:
                return {"actions": list(history), "model": model}
            spec = MENU[action]
            history[action] = rows[spec.family][spec.kind]


def pair(task_id: str, task: dict, decisions: dict) -> TaskOutcomes:
    """Score irrevocable choices on their separate forecast events."""
    outcomes = {}
    for name, choice in decisions.items():
        model = choice["model"]
        cost = sum(MENU[a].cost for a in choice["actions"])
        loss = capped_loss(task["fits"][model]) if model else 1.0
        outcomes[name] = PolicyOutcome(loss, cost / FIT)
    return TaskOutcomes(task_id, outcomes)


def compare(tasks_by_id: dict, choices: list[dict]) -> tuple[list, dict]:
    paired, counts = [], defaultdict(Counter)
    for row in choices:
        key = row["id"]
        task = tasks_by_id[key]
        paired.append(pair(key, task, row["decisions"]))
        for name, choice in row["decisions"].items():
            cnt = counts[name]
            cnt["fits"] += sum(MENU[a].kind == "fit" for a in choice["actions"])
            cnt["checks"] += sum(MENU[a].kind == "check" for a in choice["actions"])
            cnt["abstentions"] += choice["model"] is None
    summary = {}
    for name in POLICIES:
        outcomes = [r.outcomes[name] for r in paired]
        summary[name] = {
            "tasks": len(outcomes),
            **counts[name],
            "mean_capped_forecast_loss": mean(o.loss for o in outcomes),
            "mean_reserved_fit_equivalents": mean(o.cost for o in outcomes),
            "mean_loss_plus_compute": mean(
                o.loss + DESIGN_PRICE * o.cost for o in outcomes
            ),
        }
    return paired, summary


def diagnostics(development: list[dict], audit: list[dict]) -> dict:
    """Score probability estimates for rejection and potential second-fit benefit."""

    def outcomes(row):
        fs = row["fits"]
        return (
            int(fs["simple"]["check"] == "reject"),
            int(capped_loss(fs["simple"]) - capped_loss(fs["extended"]) > DESIGN_PRICE),
        )

    def group(row, conditional, metric):
        # The simple fit bin is known in the second question only.
        return (
            row["context"] if conditional else "all",
            row["fits"]["simple"]["fit"] if metric == 1 else "unseen",
        )

    report = {}
    for m, label in enumerate(
        ("simple_screen_reject", "second_fit_gain_exceeds_price")
    ):
        out = {}
        for conditional in (False, True):
            estimates = defaultdict(lambda: [0, 0])
            for row in development:
                bucket = estimates[group(row, conditional, m)]
                bucket[0] += outcomes(row)[m]
                bucket[1] += 1
            errors = []
            actual = defaultdict(lambda: [0, 0])
            for row in audit:
                cell = group(row, conditional, m)
                positive, n = estimates[cell]
                pred = (positive + 0.5) / (n + 1)
                outcome = outcomes(row)[m]
                errors.append((outcome - pred) ** 2)
                actual[cell][0] += outcome
                actual[cell][1] += 1
            out["conditional" if conditional else "pooled"] = {
                "audit_brier": mean(errors),
                "groups": [
                    {
                        "context": cell[0],
                        "simple_fit": cell[1],
                        "development_n": estimates[cell][1],
                        "predicted": (estimates[cell][0] + 0.5)
                        / (estimates[cell][1] + 1),
                        "audit_n": n,
                        "audit_rate": positive / n,
                    }
                    for cell, (positive, n) in sorted(actual.items())
                ],
            }
        report[label] = out
    return report


def collect(root: Path, spec: dict, split: str) -> tuple[dict, list]:
    """Resume atomic batches with disjoint stage/batch streams."""
    plan = spec["artifact_sha256"]
    rows, seals = {}, []
    start_seed = MASTER_SEED + 100_000 * (1 + tuple(COUNTS).index(split))
    for start in range(0, spec["counts"][split], BATCH):
        path = root / split / f"batch-{start:05}.json"
        size = min(BATCH, spec["counts"][split] - start)
        if path.exists():
            receipt = sealed_read(path)
        else:
            data = tasks.generate(start_seed + start, size)
            receipt = sealed_write(
                path, {"plan": plan, "split": split, "start": start, "tasks": data}
            )
        if (receipt["plan"], receipt["split"], receipt["start"]) != (
            plan,
            split,
            start,
        ) or len(receipt["tasks"]) != size:
            raise ValueError(f"Checkpoint identity differs: {path}")
        rows.update(
            {f"{split}-{start + i:05}": r for i, r in enumerate(receipt["tasks"])}
        )
        seals.append(receipt["artifact_sha256"])
    return rows, seals


def run(root: Path, counts: dict | None = None) -> dict:
    """Freeze development policies, calibrate the deployment choice, then audit it."""
    spec = sealed_write(
        root / "plan.json",
        {
            "protocol": "certified-computation-synthetic-1",
            "counts": counts or COUNTS,
            "master_seed": MASTER_SEED,
            "batch": BATCH,
            "policies": list(POLICIES),
            "budget_units": BUDGET,
            "units_check_fit": [CHECK, FIT],
            "prices": list(PRICES),
            "design_price": DESIGN_PRICE,
            "loss_and_abstention_cap": 1,
            "delta": 0.05,
            "source": {
                Path(p).name: file_hash(Path(p))
                for p in (
                    __file__,
                    tasks.__file__,
                    evidence_decisions.__file__,
                    certified_policy_choice.__file__,
                )
            },
        },
    )
    development, dev_seals = collect(root, spec, "development")
    training = list(development.values())
    policies = Policies(training)
    policy_id = sealed_write(
        root / "frozen-policies.json",
        {
            "plan": spec["artifact_sha256"],
            "development": dev_seals,
            "first_actions": {
                group: policies.next(group, ())[0] for group in policies.problems
            },
        },
    )["artifact_sha256"]
    reports = {}
    for split in ("calibration", "audit"):
        tasks_by_id, evidence_ids = collect(root, spec, split)
        frozen = sealed_write(
            root / split / "choices.json",
            {
                "policy": policy_id,
                "batch_seals": evidence_ids,
                "choices": [
                    {
                        "id": key,
                        "decisions": {
                            name: policies.choose(name, observed(task))
                            for name in POLICIES
                        },
                    }
                    for key, task in tasks_by_id.items()
                ],
            },
        )
        paired, reports[split] = compare(tasks_by_id, frozen["choices"])
        if split == "calibration":
            gate = sealed_write(
                root / "calibration-gate.json",
                {
                    "choices": frozen["artifact_sha256"],
                    **certify_policy(
                        paired,
                        reference=POLICIES[0],
                        challengers=POLICIES[1:],
                        price_interval=PRICES,
                        loss_cap=1.0,
                        cost_cap=BUDGET / FIT,
                        delta=0.05,
                        independent_calibration=True,
                    ),
                },
            )
        else:
            forecasts = diagnostics(training, list(tasks_by_id.values()))
    return sealed_write(
        root / "summary.json",
        {
            "plan": spec["artifact_sha256"],
            "frozen_policies": policy_id,
            "gate": gate,
            "reports": reports,
            "probability_predictions": forecasts,
            "official_validation_opened": False,
            "official_test_opened": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with _lock(args.root / "worker.lock"):
        result = run(args.root)
    print(
        result["gate"]["status"],
        result["gate"]["selected"],
        content_hash(result["reports"]),
    )


if __name__ == "__main__":
    main()
