"""Cross-check selected equations on all issued schedules with a second integrator."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import issue, requests
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import detached, policy
from scripts.validation_review import replay

from . import archives, cohort, design, evaluate

KEY = ids.DIGEST
ROOT = design.OUTPUT / "qa/equations"


def _identity(training: str, issued: str) -> dict:
    return {
        "training": training,
        "issued": issued,
        "code": ids.sha(Path(__file__)),
        "renderer": ids.sha(Path(replay.__file__)),
    }


def _run(
    root: Path,
    token: str,
    folder: Path,
    item: dict,
    designs: list,
    forecasts: list,
    n: int,
) -> dict:
    """Memoize only by full fitted rule, input and prediction equivalence."""
    with _lock(root / token):

        def check() -> dict:
            result = replay._check(folder, item, designs, forecasts)
            result.pop("selection")  # varies with the decision receipt
            return result | {"training_count": n}

        result = locks.stage(root / token, "equations", token, check)
    return {
        "hash": content_hash(result),
        "max_gap": max(result["alternate_gap_sd"]),
        "train_gap": max(result["alternate_gap_sd"][:n]),
        "val_gap": max(result["alternate_gap_sd"][n:]),
        "model": result["model"],
        "events": len(designs),
    }


def equivalent(selection: dict, task: dict, designs: list, forecasts: list) -> str:
    """Reuse only after verifying equality of all numerical content."""
    origin = {k: v for k, v in selection.items() if k not in (KEY, "revision")}
    semantics = {
        k: v for k, v in task["binding"].items() if k not in (KEY, "selection")
    }
    return content_hash([origin, semantics, task["scales"], designs, forecasts])


def _collect(directory, registered, public, arm, temp, active, plan):
    version = registered["arms"][arm]
    train = ids.read(directory / "train/complete.json", version["train"])
    method = ids.read(directory / "method/method.json", version["method"])
    accounts = ids.read(evaluate.archive(arm) / "effort.json", version["effort"])
    archive = directory / "method/MODELS.zip"
    if ids.sha(archive) != method["models"] or accounts["archive"] != method["models"]:
        raise ValueError("Different numerical model archive")
    detached.unpack(archive, temp, method["manifest"])
    schedules, forecasts = {}, {}
    for split, reference in (("train", train), ("val", public["arms"][arm])):
        folder = directory / split
        raw = ids.read(folder / "requests.json", reference["request"])
        rows = ids.read(folder / "issued/predictions.json", reference["predictions"])
        issue.validate(method, raw, rows)
        schedules[split] = requests.schedules(method, raw)
        forecasts[split] = rows["predictions"]
    assignments = {}
    for name, task in method["tasks"].items():
        bind = task["binding"]
        tag = bind["public"]
        selected = ids.read(temp / tag / "selection.json", bind["selection"])
        rule = selected["primary"]
        acct = accounts["tasks"][name]
        if (
            not rule
            or selected["revision"] != acct["decision"]
            or list(policy.cost(rule)) != acct["cost"]
        ):
            raise ValueError("Missing numerical rule or unverified complexity")
        batch = schedules["train"][tag] + schedules["val"][tag]
        records = forecasts["train"][tag] + forecasts["val"][tag]
        token = content_hash([plan, equivalent(selected, task, batch, records)])
        refs = (
            ROOT,
            token,
            temp / tag,
            task,
            batch,
            records,
            len(schedules["train"][tag]),
        )
        active.setdefault(token, refs)
        assignments[name] = {
            "token": token,
            "selection": bind["selection"],
            "model": content_hash(rule),
            "formula": content_hash(archives.mathematical(rule)),
            "choice": rule["choice"],
            "cost": acct["cost"],
        }
    return assignments


def _confirm(table: dict, results: dict) -> None:
    if set(results) != {
        entry["token"] for row in table.values() for entry in row.values()
    }:
        raise ValueError("Missing numerical replay")
    for arm, versions in table.items():
        for name, v in versions.items():
            if results[v["token"]]["model"] != v["model"]:
                raise ValueError(f"Replay differs for {arm} {name}")


def verify(training: str, issued: str, workers: int) -> dict:
    """Unpack all controls before replay. This operation needs no answer key."""
    registered = cohort._read_cohort(cohort.DEST, training)
    public = cohort.check_issued(training, issued)
    with _lock(ROOT), ExitStack() as stack:
        pin = ids.write(ROOT / "plan.json", _identity(training, issued))
        active = {}
        mapping = {}
        for arm in evaluate.policies():
            temp = Path(stack.enter_context(TemporaryDirectory(dir=ROOT)))
            mapping[arm] = _collect(
                evaluate.ROOT / arm, registered, public, arm, temp, active, pin[KEY]
            )
        print("replaying", len(active), "distinct selections", flush=True)
        results = execute(_run, active, workers)
        _confirm(mapping, results)
        return ids.write(
            ROOT / "verified.json",
            {
                "plan": pin[KEY],
                "assignments": mapping,
                "replays": results,
                "max_gap": max(x["max_gap"] for x in results.values()),
            },
        )


def read(verified: str, training: str, issued: str) -> tuple[dict, dict]:
    report = ids.read(ROOT / "verified.json", verified)
    if report["plan"] != content_hash(_identity(training, issued)):
        raise ValueError("Unmatched replay plan")
    _confirm(report["assignments"], report["replays"])
    models = {}
    for token, row in report["replays"].items():
        if Path(token).name != token or len(token) != 64:
            raise ValueError("Malformed equation reference")
        entry = sealed_read(ROOT / token / "equations.json")
        if entry["plan"] != token or content_hash(entry["value"]) != row["hash"]:
            raise ValueError("Changed equations")
        models[token] = entry["value"]
    return report, models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", required=True)
    parser.add_argument("--issued", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    outcome = verify(args.training, args.issued, args.workers)
    print(outcome[KEY], outcome["max_gap"])
