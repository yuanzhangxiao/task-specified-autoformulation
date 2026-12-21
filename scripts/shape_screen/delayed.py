"""When to open the same three additional shapes under a fixed fitting budget.

Reproduce the starter-only trajectory independently. At every proper prefix
record the recommendation, then measure the cost of opening or restricting
the menu from that point onward, regardless of the recommendation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import fit, parents, prepare, run, search
from scripts.graph_release import locks

from . import choice, probes


@dataclass(frozen=True)
class State:
    spec: dict
    evaluation: dict
    used: tuple[str, ...] = ()
    history: tuple[dict, ...] = ()

    def summary(self):
        n = sum(v["solves"] for v in self.history)
        if n > 2 * search.ROUNDS or len(self.history) != search.ROUNDS:
            raise ValueError("Incorrect budget")
        return {
            "nmse": self.evaluation["scores"]["nmse"],
            "solves": n,
            "history": list(self.history),
        }


def advance(folder, pin, box, reference, state, arm):
    """Replay one ordinary or expanded visit with the original guard and start IDs."""
    case = box["case"]
    visit = len(state.history)
    menu = search.menu(box["slots"], search.families(arm, visit))
    spec = state.spec
    now = state.evaluation
    used = state.used
    token = content_hash([pin, arm, visit, spec, used, now["scores"]])
    folder.mkdir(exist_ok=True)
    plan = locks.stage(
        folder,
        f"rank-{visit}",
        token,
        lambda: search.rank(parents.engine(case, spec), menu, set(used)),
    )
    chosen = plan["chosen"]
    item = {
        "arm": arm,
        "status": "no new local direction",
        "solves": 0,
        "chosen": chosen,
    }
    if chosen:
        expr = chosen["expression"]
        child, gain = search.append(spec, case["target"], expr)
        if gain != chosen["gain"] or expr not in menu or expr in used:
            raise ValueError("Unmatched term or repeated choice")
        used = (*used, expr)
        trial_key = content_hash([token, child])

        def save(i, fn):
            return locks.stage(folder, f"solve-{visit}-{i}", trial_key, fn)

        trial = locks.stage(
            folder,
            f"trial-{visit}",
            trial_key,
            partial(
                fit.attempt,
                case,
                child,
                reference["report"],
                now["report"],
                visit,
                save,
            ),
        )
        item.update(status=trial["status"], solves=len(trial["trials"]))
        if trial["status"] == "improved":
            spec, now = trial["model"], trial["evaluation"]
    item["retained"] = now["scores"]["nmse"]
    return State(spec, now, used, (*state.history, item))


def trace(path, key, box, initial):
    """Retain the complete computational state at each possible branch point."""
    state = State(box["case"]["spec"], initial)
    prefixes = []
    requests = []
    for i in range(search.ROUNDS):
        # Keep the original binding scale and rank from the current fit only.
        at_node = box | {"case": box["case"] | {"spec": state.spec}}
        checkpoint = content_hash([key, i, state.spec, state.history])
        out = locks.stage(
            path, f"decision-{i}", checkpoint, partial(probes.scalar, at_node)
        )
        if (
            abs(out["comparisons"]["keep"]["mean"] - state.evaluation["scores"]["nmse"])
            > 1e-5
        ):
            raise ValueError("Screen and current equation disagree")
        requests.append(out["action"])
        prefixes.append(state)
        state = advance(path / "starter", key, box, initial, state, "small")
    return prefixes, state, requests


def compare(path, key, box, initial):
    prefixes, starter, actions = trace(path, key, box, initial)
    openings = []
    for i, before in enumerate(prefixes):
        state = before
        for _ in range(i, search.ROUNDS):
            state = advance(
                path / f"after-{i}", key, box, initial, state, "three_shapes"
            )
        openings.append(state.summary())
    first = next((i for i, action in enumerate(actions) if action == "ask"), None)
    record = starter.summary()
    return {
        "starter": record,
        "opening": openings,
        "decisions": actions,
        "first": first,
        "routed": record["nmse"] if first is None else openings[first]["nmse"],
    }


def _one(job):
    target, source, ref, pin = job
    box = prepare.snapshot(source, ref)
    label = ref["label"]
    path = target / label
    key = content_hash([pin, ref])
    with _lock(path):
        initial = locks.stage(
            path, "reference", key, partial(fit.reference, box["case"])
        )
        result = locks.stage(
            path, "result", key, partial(compare, path, key, box, initial)
        )
    print(
        label,
        result["decisions"],
        result["starter"]["nmse"],
        [q["nmse"] for q in result["opening"]],
        flush=True,
    )
    return label, result


def verify(source, index, results):
    """Only after the decisions, compare both endpoints with the original controls."""
    controls = sealed_read(source / "controls/summary.json")
    plan = sealed_read(source / "controls/plan.json")
    if (
        controls["plan"] != plan["artifact_sha256"]
        or plan["code"] != run.identity()
        or plan["config"]["index"] != index["artifact_sha256"]
        or set(controls["cases"]) != set(results)
    ):
        raise ValueError("Unmatched controls")
    for name, value in results.items():
        for k, v in [
            ("small", value["starter"]),
            ("three_shapes", value["opening"][0]),
        ]:
            other = controls["cases"][name]["arms"][k]
            if other["solves"] != v["solves"] or abs(other["nmse"] - v["nmse"]) > 1e-10:
                raise ValueError(f"Endpoint mismatch for {name}/{k}")
    return controls["artifact_sha256"]


def identity():
    return {
        "run": run.identity(),
        "screen": {
            Path(p).name: content_hash(Path(p).read_text())
            for p in (__file__, choice.__file__, probes.__file__)
        },
    }


def study(root: Path, source: Path, workers: int = 1):
    index = prepare.check(source)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"parents": index["artifact_sha256"]}, code)
        jobs = [
            (root, source, ref, pin)
            for ref in index["tasks"].values()
            if "label" in ref
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(pool.map(_one, jobs))
        confirmed = verify(source, index, results)
        if code != identity() or index != prepare.check(source):
            raise ValueError("Changed experiment during comparison")
        return sealed_write(
            root / "summary.json",
            {"plan": pin, "replicated": confirmed, "cases": results},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    opt = cli.parse_args()
    print(study(opt.root, opt.source, opt.workers)["artifact_sha256"])
