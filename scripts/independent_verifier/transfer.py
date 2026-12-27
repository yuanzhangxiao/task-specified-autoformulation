"""Replay measured trajectories and verify the same properties on every enrollment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.effect_verifier import comparison, study
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay

from . import fit_panel, fixed, observe, requirements, selection, training

PRIMARY = "1bd2db25870ec674d33ffcb81f9b95107c49827bbe2ee6b8ab4bb7e7b63ac2cd"


def plan(fits: str, design: str) -> dict:
    return {
        "design": design,
        "fits": fits,
        "primary": PRIMARY,
        "supplied": fixed.method(),
        "engine": ids.content_hash(study.method("")),
        "measurement": ids.sha(Path(observe.__file__)),
        "evaluation": ids.sha(Path(__file__)),
    }


def one(t: training.Training, scope: dict, name: str, fit: dict) -> dict:
    """Remove names after interpretation. Check decisions are unchanged."""
    probes = selection.probes(scope, t.brief)
    model, cost = observe.assemble(t, fit, probes)
    error = fit["result"]["loss"]
    result = selection.record(t.brief, scope, model, name, error, cost)
    b, _ = replay.rename(t.brief, [])
    if (
        selection.record(b, comparison._strip(scope), model, name, error, cost)
        != result
    ):
        raise ValueError("Visible names changed a judgment")
    return result


def assess(args) -> tuple[str, str]:
    """Obtain the scientific contract after authenticating the entire fitting pool."""
    src, dest, archive, fit_digest, method, scope_map, ticket, verify = args
    t = training.receive(src)
    fits = fit_panel.restore(src, archive, fit_digest, method)
    code = requirements.prompt_hash(t.brief)[:16]
    scope = requirements.compile_scope(t.brief, scope_map[code])
    models, failures = {}, {}
    with _lock(dest):
        for name, fit in sorted(fits.items()):
            result = fit["result"]
            if result["issues"]:
                failures[name] = {
                    "stage": "fit" if result["work"] else "grammar",
                    "issues": result["issues"],
                }
                continue
            pin = ids.content_hash([ticket, fit_digest, name, scope])
            if verify:
                row = one(t, scope, name, fit)
                ids.write(dest / (name + ".json"), {"plan": pin, "value": row})
            else:
                row = locks.stage(
                    dest, name, pin, lambda n=name, f=fit: one(t, scope, n, f)
                )
            models[name] = row
        slots = sorted(models)
        choices = selection.decide(t.brief, scope, models, slots)
        if selection.decide(t.brief, scope, models, slots[::-1]) != choices:
            raise ValueError("Candidate order changed a choice")
        receipt = ids.write(
            dest / "assessment.json",
            {
                "ticket": ticket,
                "fits": fit_digest,
                "code": code,
                "scope": scope,
                "rejected": failures,
                "selection": choices,
                "models": models,
                "measured": int(t.measured.sum()),
                "intervals": len(t.measured),
                "noisy": t.noisy,
            },
        )
    return src.name, receipt[ids.DIGEST]


def campaign(
    root: Path,
    reader: Path,
    fits: str,
    workers: int,
    *,
    design: str = fit_panel.DESIGN,
    verify=False,
) -> str:
    tasks = fit_panel.design(root, design)
    records = ids.read(root / "fits/index.json", fits)
    if (
        records["plan"] != fit_panel.plan(root / "fits", design)
        or records["results"].keys() != tasks.keys()
    ):
        raise ValueError("Unrecognized run plan or incomplete roster")
    dest = root / "verification"
    with _lock(dest):
        mapping = requirements.supplied(reader)
        ticket = ids.write(dest / "plan.json", plan(fits, design))[ids.DIGEST]
        work = [
            (
                root / "packets" / k,
                dest / k,
                root / "fits" / k,
                digest,
                records["plan"],
                mapping,
                ticket,
                verify,
            )
            for k, digest in sorted(records["results"].items())
        ]
        out = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, pin in pool.map(assess, work):
                out[key] = pin
                print(len(out), "/", len(work), key, flush=True)
        return ids.write(dest / "index.json", {"method": ticket, "results": out})[
            ids.DIGEST
        ]


def load(root: Path, pin: str) -> dict:
    dest = root / "verification"
    index = ids.read(dest / "index.json", pin)
    context = ids.read(dest / "plan.json", index["method"])
    if ids.content_hash(plan(context["fits"], context["design"])) != index["method"]:
        raise ValueError("Changed verifier")
    receipt = ids.read(root / "fits/index.json", context["fits"])
    if receipt["results"].keys() != index["results"].keys():
        raise ValueError("Incomplete grading")
    data = {}
    for key, digest in index["results"].items():
        row = ids.read(dest / key / "assessment.json", digest)
        if (
            row["ticket"] != index["method"]
            or row["fits"] != receipt["results"][key]
            or row["models"].keys() & row["rejected"].keys()
        ):
            raise ValueError("Mixed assessments")
        data[key] = row
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fits")
    p.add_argument("--reader", type=Path, default=Path("output") / fixed.READER)
    p.add_argument("--design", default=fit_panel.DESIGN)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        "Assessment",
        campaign(
            args.root,
            args.reader,
            args.fits,
            args.workers,
            design=args.design,
            verify=args.verify,
        ),
    )
