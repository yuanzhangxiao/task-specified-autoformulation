"""Training-only operation comparison on both frozen expansion opportunities."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol, records, trial
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import joint, run, search

from . import archives, competition, design, sites, stops, swap

KEY = ids.DIGEST


def policy(arm: str) -> tuple[int, str]:
    if arm not in design.controls()["source_controls"]:
        raise ValueError("Unexpected source comparison")
    stage, source = arm.split("_")
    return ("first", "last").index(stage), source


def _attempt(job, proof, origin, decision, step, menu, source):
    """Keep final receipts for every affected equation and response attempt."""
    path = job.folder / "decision.json"
    with _lock(job.folder):
        if path.exists():
            out = run.check_folder(job.folder, job.key)
        else:
            prefix = swap.replace(job, origin, decision["prefix"], step, menu, source)
            result = joint.apply(job, proof, prefix, job.folder)
            out = ids.write(
                path,
                locks.plain(
                    {
                        "key": job.key,
                        "public": decision["public"],
                        "original_graph": decision["original_graph"],
                        "parent": decision[KEY],
                        "menu": content_hash(menu),
                        "step": step,
                        "source": source,
                        "prefix": prefix,
                        "result": result,
                        "receipts": run.receipts(job.folder),
                    }
                ),
            )
        if (
            out["menu"] != content_hash(menu)
            or out["parent"] != decision[KEY]
            or out["step"] != step
            or out["source"] != source
            or out["public"] != decision["public"]
        ):
            raise ValueError("Changed source, round or incumbent")
        return out


def details(menu: dict | None, kind: str, step: int, result: dict) -> dict:
    """Distinguish an available suggestion, a fitted term and a surviving term."""
    info = {"stage": step, "source": kind, "record": result[KEY]}
    if menu is None:
        return info | {"opportunity": False, "reused": True}
    prefix = result["prefix"]
    terms = result["result"]["rule"]["model"]["terms"]
    attempted = [a for a in prefix["slots"] if a["tag"].startswith(f"expand{step}-")]
    proposal = menu[kind]
    if [x["term"] for x in attempted] != [v["term"] if v else None for v in proposal]:
        raise ValueError("Solver did not see the assigned terms")
    log = []
    for row in attempted:
        term = row["term"]
        passed = [
            a["id"]
            for a in row["audits"]
            if not a["violations"] and not a["added_checks"]
        ]
        log.append(
            {
                "tag": row["tag"],
                "term": term,
                "calls": row["calls"],
                "admitted": passed,
                "retained": bool(term and term in terms),
            }
        )
    return info | {
        "opportunity": True,
        "reused": menu[kind] == menu["bank"],
        "fits": log,
        "menu": content_hash(menu),
        **{
            k: menu[k]
            for k in ("label", "physical", "status", "ask", "active", "novel")
        },
    }


def _one(root, dest, name, info, pins, questions, menu_id):
    origin, decision, initial = design.case(root, name, info)
    _, _, proof, study = run.case(root / "run", root / "compiled", name, info["ref"])
    screens = {}
    directory = dest / "menus" / decision["public"]
    if decision["result"]:
        prefix = decision["prefix"]
        earlier = []
        with _lock(directory):
            for i, inc in enumerate(sites.anchors(origin, prefix)):
                tag = f"expand{i}-ranking"
                ranking = ids.read(origin / (tag + ".json"), decision["receipts"][tag])
                if i in questions:
                    row = questions[i]
                    key = content_hash([menu_id, decision[KEY], row])
                    screens[i] = trial.save(
                        directory,
                        tag,
                        key,
                        lambda r=row, x=inc, b=earlier, rank=ranking: competition.menu(
                            study, prefix["grid"], x, b, r, rank
                        ),
                    )
                elif sites.locate(study, prefix["grid"], inc)[0] is not None:
                    raise ValueError("Unaccounted expansion opportunity")
                earlier = [item["term"] for item in ranking["value"]["bank"]]
    if screens.keys() != questions.keys():
        raise ValueError("Unexpected question without placement")
    outputs = {}
    for arm, pin in pins.items():
        step, kind = policy(arm)
        menu = screens.get(step)
        # No changes to the effective shortlist imply the same deterministic suffix.
        candidate = decision
        if menu is not None and menu[kind] != menu["bank"]:
            folder, key = protocol.assignment(dest / arm, pin, info["ref"])
            job = search.Search(study, folder, key, decision["prefix"]["grid"])
            candidate = _attempt(job, proof, origin, decision, step, menu, kind)
        rule, graph, report, slots, _, reason = stops.stop("frozen", candidate)
        work = archives.effort(decision, rule, slots, menu is not None, reason)
        if rule and work["by_stage"] != candidate["result"]["effort"]:
            raise ValueError("Unmatched effort after proposal")
        outputs[arm] = archives.store(
            root,
            dest / arm,
            pin,
            info["spec"],
            initial,
            rule,
            graph,
            report,
            work,
            details(menu, kind, step, candidate),
        )
    print("training", name, [d["status"] for d in screens.values()], flush=True)
    return outputs


def experiment(root: Path, dest: Path, prompts: Path, workers: int) -> dict:
    """Use one cached batch for both policies. No scoring keys enter this process."""
    primary = design.method()
    questions, meta = competition.requests(prompts, primary)
    roster = design.roster(root, primary)
    config = design.experiment(primary, "source-match") | {"calls": meta}
    shared = design.sources(
        "archives", "competition", "sites", "stops", "swap", "source"
    )
    with ExitStack() as stack:
        stack.enter_context(_lock(dest / "menus"))
        menu_id = locks.pin(dest / "menus", config, shared)
        pins = {}
        for arm in design.controls()["source_controls"]:
            stack.enter_context(_lock(dest / arm))
            pins[arm] = locks.pin(
                dest / arm, config | {"arm": arm, "menu": menu_id}, shared
            )
        jobs = {
            k: (root, dest, k, v, pins, questions.get(k, {}), menu_id)
            for k, v in roster.items()
        }
        results = execute(_one, jobs, workers)
        finished = {}
        for arm, pin in pins.items():
            tasks = {name: v[arm] for name, v in results.items()}
            version = archives.finish(dest / arm, pin, arm, tasks)
            finished[arm] = version[KEY]
            print(arm, version["totals"], flush=True)
        records.same(
            competition.requests(prompts, primary),
            (questions, meta),
            "Response changed during comparison",
        )
        return ids.write(
            dest / "menus" / "verified.json",
            {"plan": menu_id, "arms": finished, "calls": meta},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root", type=Path, default=design.ROOT)
    parser.add_argument("--dest", type=Path, default=design.OUTPUT / "controls")
    parser.add_argument("--prompts", type=Path, default=design.OUTPUT / "prompts")
    args = parser.parse_args()
    print(experiment(args.root, args.dest, args.prompts, args.workers)[KEY])
