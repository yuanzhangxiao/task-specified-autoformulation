"""Re-evaluate all opposing returns with a common ODE and observation map."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import fixed, selection
from scripts.mechanism_effects import system

from . import corpus, observation, readout, replay, run, verify

PROTOCOL = ids.PROJECT / "docs/PHASE_C_FLOW_READOUT_ADDENDUM.md"
FOLDER = "observations"
FIRST = "2908096e9086b14722fe318f4a7155a351999e2c5f2a6ff70312d841ce5e1463"


def method() -> dict:
    return {
        "protocol": ids.sha(PROTOCOL),
        "original": FIRST,
        "implementation": {
            Path(p).name: ids.sha(Path(p))
            for p in (observation.__file__, readout.__file__, __file__)
        },
    }


def needed(rows: dict) -> list[str]:
    return sorted(
        k
        for k, p in rows.items()
        if any(
            item["kind"] == "opposing_recovery"
            for line in p["program"]["lines"]
            for item in line["claims"]
        )
    )


def update(check: dict, ctx: verify.Context, t, m: verify.Fit, s: system.System):
    """Preserve every non-recovery test and all observed and ordinary returns."""
    if check["kind"] != "opposing_recovery":
        return check, None
    (q,) = [q for q in ctx.steps if all(check[k] == v for k, v in asdict(q).items())]
    finding = readout.attribute(t, m, q, ctx.steps[q], s, display=True)
    chart = finding.pop("figures", None)
    for k in ("expected", "fitted", "reproduced", "matched", "missing_controls"):
        if check["evidence"].get(k) != finding.get(k):
            raise ValueError("Response evidence changed")
    return verify.apply_role(q, finding) | {"citation": check["citation"]}, chart


def unchanged(old: dict, new: dict):
    """Admissibility, prediction accuracy and the numerical reference are fixed."""
    for scope in ("declared", "complete"):
        x, y = old[scope], new[scope]
        for k in ("qualified", "band"):
            if x[k] != y[k]:
                raise ValueError("Different selection set")
        for k in ("key", "loss"):
            if x["reference"][k] != y["reference"][k]:
                raise ValueError("Different numerical fit")


def recheck(
    j: corpus.Job,
    root: Path,
    previous: dict,
    calibration: dict,
    inherited,
    masked: bool,
) -> dict:
    t, program, law = j.public(root)
    t, ctx = replay.armed(t, program, law, calibration, masked=masked)
    if (
        not ctx.steps
        or previous["program"] != locks.plain(asdict(program))
        or previous["models"].keys() != j.old["models"].keys()
    ):
        raise ValueError("Unrecognized scope or fit")
    delta, figures = {}, {}
    revised, joint = [], []
    for name, receipt in sorted(previous["models"].items(), reverse=masked):
        old = selection.candidate(name, j.old["models"][name], "effects")
        m = replay.restore(j, root, t, name)
        if name in j.fits:
            sys = system.fitted(t.brief, t.data.mesh, j.fits[name])
        elif name == "parent" and j.code in inherited:
            sys = inherited[j.code]
        else:
            raise ValueError("Unbound realization")
        patch = {}
        views = []
        for cat in ("checks", "optional"):
            output = []
            for i, row in enumerate(receipt[cat]):
                updated, chart = update(row, ctx, t, m, sys)
                output.append(updated)
                if chart is not None:
                    views.append({"category": cat, "check": i, "chart": chart})
            patch[cat] = output
        if views:
            figures[name] = views
        checks = patch["checks"]
        c = replay.candidate(m, old, checks)
        b = replay.candidate(m, old, checks + list(old.findings[1:]))
        if receipt["eligible"]:
            revised.append(c)
            joint.append(b)
        delta[name] = patch | {
            "grade": c.grade("protected"),
            "both": b.grade("protected"),
            "penalties": list(c.penalties("protected")),
        }
    result = {
        "selection": replay.arm_summary(revised, program.covered),
        "both": replay.arm_summary(joint, program.covered),
    }
    for key, r in result.items():
        unchanged(previous[key], r)
    return locks.plain(result | {"changes": delta, "charts": figures})


def compare(base: Path, dest: Path, *, verify_again: bool = False) -> str:
    """Resume per original comparison pool. Replay with new aliases on request."""
    initial, rows = run.load(dest / "run2", FIRST)
    pool = dest / FOLDER
    with _lock(pool):
        inputs = corpus.Inputs.load(base)
        if (
            inputs.jobs.keys() != rows.keys()
            or corpus.calibration(inputs) != initial["calibration"]
        ):
            raise ValueError("Different public cohort")
        jobs = needed(rows)
        original = {
            j.code
            for k in jobs
            if (j := inputs.jobs[k]).old["models"].keys() - j.fits.keys()
        }
        inherited = (
            {
                code: b.group.build("parent")[0]
                for code, _, b, _ in fixed.records(base)
                if code in original
            }
            if original
            else {}
        )
        plan = method()
        pin = ids.write(pool / "method.json", plan)[ids.DIGEST]
        folder = pool / "pools"
        index = {}
        for key in sorted(jobs, reverse=verify_again):
            j = inputs.jobs[key]
            ticket = j.parent(pin)
            path = folder / (key + ".json")

            def compare_one(j=j, key=key):
                return recheck(
                    j,
                    inputs.source.root,
                    rows[key],
                    initial["calibration"],
                    inherited,
                    verify_again,
                )

            if verify_again:
                ids.read(
                    path, ids.content_hash({"plan": ticket, "value": compare_one()})
                )
            else:
                locks.stage(folder, key, ticket, compare_one)
            index[key] = ids.sha(path)
            print(len(index), len(jobs), key, flush=True)
        if method() != plan or run.method() != initial["engine"]:
            raise ValueError("Method changed")
        receipt = ids.write(pool / "index.json", {"method": pin, "jobs": index})[
            ids.DIGEST
        ]
        if verify_again:
            ids.write(
                pool / "repeated.json",
                {"repeat": receipt, "masked": len(index), "reversed": True},
            )
        return receipt


def load(dest: Path, pin: str, *, require_repeat: bool = True):
    """Return merged results with both earlier versions and the raw paired displays."""
    initial, pools = run.load(dest / "run2", FIRST)
    root = dest / FOLDER
    index = ids.read(root / "index.json", pin)
    ids.read(root / "method.json", index["method"])
    if index["method"] != ids.content_hash(method()) or sorted(index["jobs"]) != needed(
        pools
    ):
        raise ValueError("Changed method or incomplete receipt")
    if require_repeat:
        ids.read(
            root / "repeated.json",
            ids.content_hash(
                {"repeat": pin, "masked": len(index["jobs"]), "reversed": True}
            ),
        )
    charts = {}
    for key, pool in pools.items():
        pool["first"] = pool["selection"]
        for r in pool["models"].values():
            r["initial"] = r["grade"]
        if key not in index["jobs"]:
            continue
        path = root / "pools" / (key + ".json")
        if ids.sha(path) != index["jobs"][key]:
            raise ValueError("Mismatched pool")
        update = sealed_read(path)["value"]
        if update["changes"].keys() != pool["models"].keys():
            raise ValueError("Missing fit")
        charts[key] = update["charts"]
        for slot, row in update["changes"].items():
            pool["models"][slot].update(row)
        for k in ("selection", "both"):
            unchanged(pool[k], update[k])
            pool[k] = update[k]
    return initial, pools, charts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verify", dest="verify_again", action="store_true")
    args = cli.parse_args()
    receipt = compare(**vars(args))
    load(args.dest, receipt, require_repeat=args.verify_again)
    print(receipt, flush=True)
