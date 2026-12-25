"""Last prospective comparison, independent repeats of the transfer designs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.constructed_assessment import task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import reserve, study

from . import confirm, metrics, score, transfer, verify

SEED = 868190517
RULES = {
    "independent": "depth",
    "likelihood": "joint_depth",
    "reserve": "reserve_depth",
}


def _counts(rows: list[dict], key: str) -> dict:
    """Separate influence, history and the two kinds of wrong exclusion."""
    return {
        "n": len(rows),
        "active": sum(r["true_effect"] for r in rows),
        "has_history": sum(r["true_history"] for r in rows),
        "effects": sum(r["true_effect"] and r[key] >= 1 for r in rows),
        "memory": sum(r["true_history"] and r[key] == 2 for r in rows),
        "false_influence": sum(r["class"] == "N" and r[key] >= 1 for r in rows),
        "false_history_given_current": sum(
            r["class"] == "C" and r[key] == 2 for r in rows
        ),
    }


def _delta(rows: list[dict], depth: int) -> dict:
    """Compare power at each stage. Resample all cases paired by design."""
    group = []
    for r in rows:
        valid = r["x_count"] > 0 and "NCH".index(r["class"]) >= depth
        group.append(
            {
                **{k: r[k] for k in ("block", "class", "family", "regime")},
                "brier_central": int(r["reserve_depth"] >= depth) if valid else None,
                "brier_reference": int(r["depth"] >= depth) if valid else None,
            }
        )
    return metrics.contrast(group, "reference")


def _stats(rows):
    def decisions(group):
        return {k: _counts(group, level) for k, level in RULES.items()}

    return {
        "all": decisions(rows),
        "informative_design": decisions([r for r in rows if r["x_count"] > 0]),
        "regime": {
            k: decisions([r for r in rows if r["regime"] == k])
            for k in sorted({r["regime"] for r in rows})
        },
        "effect_difference": _delta(rows, 1),
        "history_difference": _delta(rows, 2),
        "retention": {
            str(d): {
                "previous": sum(r["depth"] >= d for r in rows),
                "lost": sum(r["depth"] >= d > r["reserve_depth"] for r in rows),
                "gained": sum(r["reserve_depth"] >= d > r["depth"] for r in rows),
            }
            for d in (1, 2)
        },
        "probabilities": verify.summarize(rows)["all"],
    }


def run(
    stage: str, folder: Path, previous: str | None = None, workers: int = 1
) -> dict:
    pos = ("issue", "assess", "score").index(stage)
    if bool(previous) != bool(pos):
        raise ValueError("Supply the preceding receipt after issue")
    with _lock(folder):
        if pos:
            storage.read(
                folder / ("issue.json" if pos == 1 else "assess.json"), previous
            )
        root = folder / "fits"
        data = folder / "public-experiment"
        files = (
            __file__,
            reserve.__file__,
            confirm.__file__,
            metrics.__file__,
            score.__file__,
        )
        token = locks.pin(
            folder,
            {"seed": SEED, "size": task.settings()["size"]},
            {Path(f).name: ids.sha(Path(f)) for f in files},
        )
        draws = {}
        for d in transfer.draws(seed=SEED):
            if d.identifier in draws:
                raise ValueError("Repeated case")
            draws[d.identifier] = d
        protocol = confirm._protocol(folder, draws)
        roster = {
            i: storage.export(data / "public" / (i + ".json"), d.public)
            for i, d in draws.items()
        }
        manifest = storage.export(data / "manifest.json", roster)
        bank = study.run("issue", data, root, manifest, workers)["bank"]
        pre = storage.export(
            folder / "issue.json",
            {**protocol, "bank": bank, "plan": token, "manifest": manifest},
        )
        if not pos:
            return {"issue": pre, "bank": bank, "n": len(draws)}
        if pos == 1 and pre != previous:
            raise ValueError("Forecasts changed")
        outcomes = storage.export(
            data / "b.json", {i: d.outcomes for i, d in draws.items()}
        )
        results = study.run("assess", data, root, manifest, workers, bank, outcomes)[
            "results"
        ]
        joint = confirm._joint(root, data, bank, results)
        decisions = study.decisions(root, results)
        tested = {
            i: reserve.combine(r["protected_ranks"], joint[i], task.settings()["size"])
            for i, r in decisions.items()
        }
        done = {
            "parent": pre,
            "independent": results,
            "registered": storage.export(folder / "joint.json", joint),
            "reserve": storage.export(folder / "reserve.json", tested),
        }
        digest = storage.export(folder / "assess.json", done)
        if pos == 1:
            return {"assess": digest, **done}
        if previous != digest:
            raise ValueError("Decisions changed")
        label_sha = storage.export(
            data / "truth.json", {i: d.truth for i, d in draws.items()}
        )
        rows = []
        for i in sorted(draws):
            r = verify._combine(i, decisions[i], joint[i], draws[i].truth)
            r["reserve_depth"] = tested[i]["depth"]
            r["reserve_survive"] = "".join(tested[i]["survive"])
            rows.append(r)
        stats = locks.stage(folder, "analysis", digest, lambda: _stats(rows))
        record = {
            "parent": digest,
            "labels": label_sha,
            "table": score.table(folder / "cases.csv", rows),
            "summary": storage.export(folder / "summary.json", stats),
        }
        return {"score": storage.export(folder / "score.json", record), **record}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("issue", "assess", "score"))
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--previous")
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
