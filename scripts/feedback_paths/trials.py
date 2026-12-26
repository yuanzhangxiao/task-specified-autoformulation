"""Restartable, fixed-slot training. No request book or omitted outputs."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import basis, flow_solve, locks, topology
from scripts.route_replay import api

from . import campaign, fit, graph, integrate, nominate, public, questions
from .public import PLAN, Brief

PARENTS = "5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f"
PUBLIC_CALLS = "63a6669e4b96a216e559d980451d1244df2922206e3db78a18675a5ed5b5d0ca"


@dataclass(frozen=True)
class Study:
    pilot: Path
    replay: Path
    folder: Path

    def load(self) -> tuple[dict, dict[str, Brief], dict]:
        index, briefs = public.roster(self.pilot)
        parents = ids.read(self.replay / "parents/manifest.json", PARENTS)["tasks"]
        if set(parents) != set(index["tasks"]):
            raise ValueError("Changed membership")
        return index, briefs, parents

    def training(self, key: str, brief: Brief, parent: str):
        """Return fitting data only. Cross-check the compiled and public order."""
        folder = self.replay / "parents" / key
        archive = api.load_parent(folder, parent)
        compiled = self.pilot / "tasks" / key / "fit/compiled/packet"
        data = api.training(folder, parent, compiled)
        if data["targets"] != brief.task.names("targets"):
            raise ValueError("Different training targets or order")
        train = integrate.Data.prepare(brief, data["rows"])
        baseline = None
        if archive["kind"] == "equation":
            baseline = (
                np.array(
                    [
                        np.concatenate([r[y][1:] for r in data["predicted"]])
                        for y in data["targets"]
                    ]
                )
                / train.mesh.unit[:, None]
            )
        return train, baseline, data


def protocol() -> dict:
    threads = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
    if not all(os.environ.get(k) == "1" for k in threads):
        raise ValueError("Set numerical libraries to one thread")
    return {
        "parents": PARENTS,
        "staging": public.PILOT,
        "proposal_protocol": PUBLIC_CALLS,
        "plan": ids.sha(PLAN),
        "runtime": _runtime(),
        "replay": api.identity(),
        "files": {
            Path(f).name: ids.sha(Path(f))
            for f in [
                __file__,
                *(
                    m.__file__
                    for m in (
                        public,
                        questions,
                        campaign,
                        nominate,
                        graph,
                        integrate,
                        fit,
                        flow_solve,
                        basis,
                        topology,
                    )
                ),
            ]
        },
    }


def charge(rec: dict):
    work = rec["work"]
    if (
        not 1 <= work["local"] <= fit.LOCAL
        or not 1 <= work["rollout"] <= fit.LIMIT - work["local"]
        or not 0 <= work["audits"] <= 3
    ):
        raise ValueError("Unexpected trial count")


def one(
    folder: Path,
    brief: Brief,
    data: integrate.Data,
    option: nominate.Option,
    parent: str,
    name: str,
) -> dict:
    """Cache by immutable question. Wall-clock evidence cannot alter the decision."""
    path = folder / (name + ".json")
    spec = locks.plain(asdict(option))
    if path.is_symlink():
        raise ValueError("Linked trial")
    if path.exists():
        rec = sealed_read(path)
        if rec["plan"] != parent or rec["option"] != spec:
            raise ValueError("Changed proposal or fitting run")
    else:
        t0, c0 = time.monotonic(), time.process_time()
        result = fit.train(brief, data, option.model, option.start)
        timing = {"seconds": time.monotonic() - t0, "cpu": time.process_time() - c0}
        rec = ids.write(
            path, {"plan": parent, "option": spec, "result": locks.plain(result)}
        )
        ids.write(
            folder / "usage" / (name + ".json"), timing | {"trial": rec[ids.DIGEST]}
        )
    charge(rec["result"])
    usage = folder / "usage" / (name + ".json")
    if usage.exists() and sealed_read(usage)["trial"] != rec[ids.DIGEST]:
        raise ValueError("Wrong timing receipt")
    return rec


def decision(choices: dict, controls: dict, parent_error: float | None) -> dict:
    """Band about the *global* minimum, never a chain of pairwise tolerances."""
    out = {}
    for arm, roster in controls.items():
        if len(set(roster)) != 20 or len(roster) != 20:
            raise ValueError("Unequal invitations")
        candidates = [k for k in roster if not choices[k]["issues"]]
        losses = {k: choices[k]["loss"] for k in candidates}
        if parent_error is not None:
            losses["parent"] = parent_error
        if not losses:
            out[arm] = {
                "key": "numerical_only",
                "qualified": [],
                "loss": None,
                "band": [],
            }
            continue
        if not all(np.isfinite(x) and x >= 0 for x in losses.values()):
            raise ValueError("Nonfinite fit score")
        best = min(losses.values())
        band = [k for k, v in losses.items() if v <= best + max(0.0001, 0.05 * best)]
        key = (
            "parent"
            if "parent" in band
            else min(band, key=lambda k: (choices[k]["cost"], losses[k], k))
        )
        out[arm] = {
            "key": key,
            "qualified": candidates,
            "loss": losses[key],
            "band": band,
            "minimum": best,
        }
    return out


def train(item):
    study, key, brief, parent, plan, offers, evidence = item
    folder = study.folder / "fits" / key
    data, base, _ = study.training(key, brief, parent)
    loss = None
    if base is not None:
        errors = ((base - data.reference) * data.mesh.weight[:, None]) ** 2
        parts = np.split(errors, np.cumsum(data.mesh.batch.sizes)[:-1], axis=1)
        loss = float(np.mean([v.mean() for v in parts]))
    desc, jobs, policies = nominate.deterministic(brief, data, base)
    decisions = []
    if offers is not None:
        additions, policies["H"], decisions = nominate.hybrid(
            brief, jobs, policies, evidence
        )
        jobs.update(additions)
    question = ids.content_hash([key, plan, parent])
    with _lock(folder):
        vouchers = {}
        results = {}
        for name, option in jobs.items():
            bound = (
                ids.content_hash([question, offers])
                if option.origin == "qwen"
                else question
            )
            receipt = one(folder, brief, data, option, bound, name)
            vouchers[name] = receipt[ids.DIGEST]
            results[name] = receipt["result"] | {"cost": option.model.cost}
        decision_file = "all" if offers else "controls"
        summary = {
            "plan": plan,
            "key": key,
            "parent": parent,
            "offers": offers,
            "settings": data.info,
            "preferences": desc,
            "parent_loss": loss,
            "rosters": policies,
            "proposals": decisions,
            "trials": vouchers,
            "selected": decision(results, policies, loss),
        }
        saved = ids.write(folder / (decision_file + ".json"), locks.plain(summary))
        if offers and (folder / "controls.json").exists():
            control = sealed_read(folder / "controls.json")
            if any(
                saved["selected"][arm] != control["selected"][arm] for arm in ("F", "D")
            ):
                raise ValueError("Hybrid changed the controls")
    print("Sealed", key, len(jobs), flush=True)
    return key, saved[ids.DIGEST]


def run(study: Study, workers: int = 1, offers: str | None = None) -> str:
    """Both controls can run while queued. Their choices cannot affect Qwen."""
    if workers not in (1, 2, 3):
        raise ValueError("Use one to three local workers")
    _, briefs, parents = study.load()
    plan = ids.write(study.folder / "fit_plan.json", protocol())[ids.DIGEST]
    records = {}
    if offers:
        if campaign.collect(study.folder, briefs, PUBLIC_CALLS) != offers:
            raise ValueError("Wrong Qwen journal")
        records = ids.read(study.folder / "proposals.json", offers)["records"]
    items = []
    for k, info in sorted(parents.items()):
        code = k.split("/")[0]
        items.append(
            (study, k, briefs[code], info["parent"], plan, offers, records.get(code))
        )
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(train, items))
    return ids.write(
        study.folder / ("all.json" if offers else "controls.json"),
        {"plan": plan, "offers": offers, "tasks": results},
    )[ids.DIGEST]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("folder", type=Path)
    return p


if __name__ == "__main__":
    parser = cli()
    parser.add_argument("--offers")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(Study(args.pilot, args.replay, args.folder), args.workers, args.offers))
