"""A matched, post-selection numerical experiment on accepted training equations."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import optimize
from scripts.graph_completion import offers, study
from scripts.graph_release import locks
from scripts.information_revision import upstream
from scripts.joint_admission import admit, fit, history, ledger
from scripts.joint_admission import method as original
from scripts.model_discovery import fit as root_fit
from scripts.model_discovery import inputs
from scripts.scratch_transfer import training

from . import choose, method, panel
from . import continuation as k


def version():
    """Separate scope from the earlier comparisons and downstream assessments."""
    return {
        "name": "fixed-graph-continuation-control",
        "inherited": p.digest(method.version()),
        "protocol": {
            "PLAN": ids.sha(
                ids.PROJECT / "docs/PHASE_C_BOUNDARY_PORTFOLIO_CONTINUATION.md"
            )
        },
        "source": {
            name: p.sha(Path(__file__).with_name(name + ".py"))
            for name in ("continuation", "continue_panel", "continue_release")
        },
        "ledger": p.sha(Path(ledger.__file__)),
    }


def _expect(ok):
    if not ok:
        raise ValueError("Unmatched prior or design")


def labels(reps):
    return sorted(f"{arm}.s{i}" for i in reps for arm in k.ARMS)


def release(home, case, rep):
    ids.exact(case["models"], set(k.ARMS))
    out = {name: {} for name in study.FIELDS}
    for arm, m in case["models"].items():
        upstream.model(home, case, arm)
        for key, field in study.FIELDS.items():
            out[key][arm + "." + rep] = m[field]
    return out


def seat(public, prior, joint, guarded, earlier, pin, code):
    """Bind all four historical stages and the order of every backup."""
    lock = p.load(prior / "training/lock.json", pin)
    plan = p.load(prior / "plan.json", lock["plan"])
    jobs, expected = panel.roster(public, joint, plan["training"], method.version())
    _expect(
        lock["method"] == code["inherited"]
        and expected == plan
        and set(lock["jobs"]) == set(plan["assignments"])
        and lock["manifest"] == plan["manifest"]
        and lock["arms"] == panel.labels(plan["repetitions"])
    )
    p0 = p.load(joint / "training/lock.json", plan["training"])
    p1 = p.load(joint / "plan.json", p0["plan"])
    ancestors, agreed = history.roster(
        public, guarded, earlier, p1["training"], original.version()
    )
    _expect(agreed == p1 and [j.name for j in jobs] == [b.name for b, _ in ancestors])
    items = []
    roster = {}
    for j, old in zip(jobs, ancestors, strict=True):
        receipt = lock["jobs"][j.name]
        home = prior / "jobs" / j.name
        orig = p.load(home / "case.json", receipt["decision"])
        rep = j.name.split("/")[1]
        _expect(
            orig["previous"] == j.entry["decision"]
            and orig["inputs"] == j.inputs
            and orig["registration"] == receipt["entry"]
            and p.sha(home / "case.json") == receipt["raw"]
            and receipt | panel.release(home, orig, rep) == receipt
        )
        items.append((j, old, receipt, home))
        roster[j.name] = dict(plan["assignments"][j.name], older=receipt["decision"])
    return items, plan | {"method": code, "training": pin, "assignments": roster}


def selected(job, raw, point):
    """Return the recipe of this exact promoted vector and its training reference."""
    meta = raw["completion"]
    where = job.source / "full"
    outcome = p.load(where / "results.json", meta["full"]["result"])
    spec = p.load(where / "plan.json", outcome["plan"])
    slot = point["slot"].rsplit(".", 1)[0]
    chosen = p.load(where / "slots" / (slot + ".json"), outcome["slots"][slot])
    key, index = slot.rsplit("-", 1)
    recipe = spec["proposals"][point["source"]][int(index)]
    _expect(
        outcome["choices"][key] == point["slot"]
        and spec["method"] == meta["method"] == p.digest(original.version())
        and spec["incumbent"] == raw["models"]["guarded"]["primary"]
        and chosen["stamp"] == ledger.stamp(spec, recipe, chosen["objective"])
        and chosen["plan"] == outcome["plan"]
        and point in chosen["endpoints"]
    )
    return spec, recipe


def apply(problem, job, ancestry, previous, home, store, signature, verify):
    base = upstream.model(home, previous, choose.PRIMARY)
    prev = previous["completion"]
    answers = dict.fromkeys(k.ARMS, base)
    audit = {
        "invited": False,
        "attempts": {},
        "winners": dict.fromkeys(k.ARMS),
        "pool": prev["pool"],
    }
    if not prev["invited"] or prev["pool"] == choose.COPIED[0] or prev["derived"]:
        return answers, audit | {"status": "no_promoted_fit"}
    t = problem.data
    pt = base["selected"]
    raw, services = panel.inherited(job)
    _expect(
        base == services[prev["pool"]]
        and pt["admissible"]
        and pt["boundary"]["verified"]
    )
    if t.noisy or not t.measured.all() or pt["result"].get("factor", 1) != 1:
        return answers, audit | {"status": "outside_precision_scope"}
    spec, recipe = selected(job, raw, pt)
    source, archive = ancestry
    baseline, incumbent, _, _ = archive.read(source)
    _expect(
        incumbent == services["guarded"]
        and p.digest(baseline) == raw["completion"]["parent"]
    )
    old = baseline["selected"]
    judge = admit.Judge.build(problem, old["model"], incumbent["selected"], old)
    reference = fit.Reference.measure(t, judge.waves, incumbent["selected"])
    _expect(
        locks.plain(asdict(reference)) == spec["limits"]
        and spec["features"] == locks.plain(judge.captures)
    )
    offer, blocks = k.offer(pt, recipe)
    field = offers.check_flow(t, offer)
    try:
        coords, error = k.coordinates(t, field, offer, blocks)
    except optimize.FAILURES as exc:
        return answers, audit | {
            "status": "unrecovered_coordinates",
            "detail": type(exc).__name__,
        }
    audit.update(
        status="continued",
        invited=True,
        source=pt["slot"],
        start_error=error,
        reference=spec["limits"],
        prior=k.measures(pt, reference),
    )
    for arm, loss in k.LOSSES.items():
        key = p.digest(
            locks.plain(
                {
                    "method": signature,
                    "data": spec["design"],
                    "point": offer.seed.identity(),
                    "limits": spec["limits"],
                    "blocks": recipe["blocks"],
                    "objective": loss,
                }
            )
        )
        filled, info = k.run_arm(
            judge, base, offer, reference, field, coords, arm, key, store, verify
        )
        answers[arm] = filled
        audit["attempts"][arm] = info
        if filled != base:
            _expect(
                filled["alternatives"] == base["alternatives"]
                and filled["selected"]["model"] == pt["model"]
            )
            audit["winners"][arm] = filled["selected"]["slot"]
    return answers, locks.plain(audit)


def _case(job, old, entry, src, plan, root, signature, verify):
    home = root / "jobs" / job.name
    cfg = {
        "plan": plan,
        "assignment": job.name,
        "input": job.inputs,
        "prior": entry["decision"],
    }

    def compute(check):
        ticket = p.save(home / "start.json", cfg, verify=check)
        problem = inputs.load(job.packet, job.request)
        _expect(problem.identity == job.inputs and not problem.records)
        prior = p.load(src / "case.json", entry["decision"])
        services, rec = apply(
            problem, job, old, prior, src, root / "attempts", signature, check
        )
        saved = {
            arm: study.save_model(home, arm, v, check) for arm, v in services.items()
        }
        _expect(
            saved[k.PRIOR] == prior["models"][choose.PRIMARY]
            and inputs.fingerprint(job.packet, job.request) == job.inputs
        )
        body = {
            "previous": entry["decision"],
            "registration": ticket,
            "inputs": job.inputs,
            "models": saved,
            "completion": rec,
        }
        seal = p.save(home / "case.json", body, verify=check)
        return {
            "entry": ticket,
            "decision": seal,
            "raw": p.sha(home / "case.json"),
            **release(home, body, job.name.split("/")[1]),
        }

    done = training.timed(home, "study", cfg, compute, verify)
    return done["result"] | {"work": done["receipt"]}


def run(
    public: Path,
    prior: Path,
    joint: Path,
    guarded: Path,
    earlier: Path,
    root: Path,
    prior_pin: str,
    *,
    verify=False,
):
    if any(
        root.resolve().is_relative_to(x.resolve())
        or x.resolve().is_relative_to(root.resolve())
        for x in (public, prior, joint, guarded, earlier)
    ):
        raise ValueError("Use a separate output directory")
    root_fit.workspace(public, root, verify, "training/lock.json")
    code = version()
    items, config = seat(public, prior, joint, guarded, earlier, prior_pin, code)
    plan = p.save(root / "plan.json", config, verify=verify)
    stamp = p.digest(code)
    records = {
        item[0].name: _case(*item, plan, root, stamp, verify)
        for item in items[:: -1 if verify else 1]
    }
    _expect(
        set(records) == set(config["assignments"])
        and code == version()
        and p.load(root / "plan.json", plan) == config
        and p.sha(public / "manifest.json") == config["manifest"]
    )
    path = root / "training/lock.json"
    pin = p.save(
        path,
        {
            "plan": plan,
            "method": stamp,
            "manifest": config["manifest"],
            "jobs": records,
            "arms": labels(config["repetitions"]),
        },
        verify=verify,
    )
    return {
        "artifact": pin,
        "sha256": p.sha(path),
        "code": stamp,
        "jobs": len(records),
        "reverse": verify,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("public", "prior", "joint", "guarded", "earlier", "root", "prior-pin"):
        parser.add_argument(
            "--" + name, type=str if name == "prior-pin" else Path, required=True
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
