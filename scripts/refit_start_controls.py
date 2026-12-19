"""Compare two training starts without changing the protected fit."""

from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import nonlinear_cases
from scripts import refit_opportunity as ro
from scripts import run_progress_fitting as progress
from scripts.run_public_cstr_discovery import checkpoint


def _bounds(screen: ro.Screen, fixed: dict) -> dict:
    """Keep each region separate. Equal output support defines a local block."""
    free = sorted(screen.initial.keys() - fixed.keys())
    v = {"scope": "unbounded_active", "free": free, "spec": screen.spec}
    result = {
        "unrestricted": screen.bound(free),
        "local_box": screen.bound(free, box=nonlinear_cases.local_box(v, 0.25)),
    }
    support = [screen.reach[k] for k in free if screen.reach[k]]
    if support:
        small = min(support, key=lambda targets: (len(targets), targets))
        if len(small) < len(screen.names):
            result["block"] = screen.bound(
                [k for k in free if screen.reach[k] == small]
            )
    return result


def _compare(spec: dict, train: list, first: dict, competition: str) -> dict:
    pooled = [
        a
        for a in first["attempts"]
        if a["stage"] == "pooled"
        and "report" in a
        and not a["replay_reasons"]
        and not a["interval"]["reasons"]
    ]
    if sorted(a["start"] for a in pooled) != [0, 1]:
        return {"status": "missing_clean_pair", "available": len(pooled)}
    # The protected stage doubles the pooled step count, then doubles for replay.
    grid = 4 * max(a["steps"] for a in pooled)
    scales = pooled[0]["report"]["fit"]["scales"]
    fixed = first["support"]["fixed"]
    points = []
    for shot in pooled:
        p = shot["parameters"]
        if shot["report"]["fit"]["scales"] != scales or any(
            p[k] != v for k, v in fixed.items()
        ):
            raise ValueError("Incomparable pooled starts")
        updated = spec | {"formula": spec["formula"] | {"parameters": p}}
        points.append((shot["start"], ro.Screen(updated, train, scales, grid)))
    (_, best), (index, trial) = sorted(points, key=lambda pair: (pair[1].loss, pair[0]))
    inc = best.incumbent(competition, eligible=True)
    bounds = _bounds(trial, fixed)
    decisions = {
        k: {
            "bound": b,
            "nmse": ro.decide(b, inc, competition=competition, nmse_only=True),
            "protected": ro.decide(b, inc, competition=competition),
        }
        for k, b in bounds.items()
    }
    # Only now inspect the actual protected outcome on the same grid.
    after = None
    for a in first["attempts"]:
        if a["stage"] == "protected" and a["start"] == index and "report" in a:
            point = a["parameters"]
            if any(point[k] != v for k, v in fixed.items()):
                raise ValueError("Changed fixed parameters")
            after = fmean(trial.score(point).values())
            if after + ro.PAD < bounds["unrestricted"]["floor"]:
                raise ArithmeticError("Broader replay contradicts unrestricted floor")
    return {
        "status": "compared",
        "start": index,
        "substeps": grid,
        "before": trial.losses,
        "incumbent": best.loss,
        "decisions": decisions,
        "broader_replay": after,
    }


def audit(source: Path, pilot: Path, out: Path) -> dict:
    """Replay the archived width-two roster, including unusable pairs."""
    for p in (source.resolve(), pilot.resolve()):
        if out.resolve().is_relative_to(p) or p.is_relative_to(out.resolve()):
            raise ValueError("Separate control inputs and outputs")
    prior, lock = progress._cohort(source)
    pairs, unsupported = progress._pairs(source, prior, lock)
    files = Path(__file__).resolve().parent.glob("*.py")
    plan = sealed_write(
        out / "plan.json",
        {
            "training_only": True,
            "lock": lock["artifact_sha256"],
            "code": progress._code(),
            "modules": content_hash({p.name: p.read_text() for p in sorted(files)}),
        },
    )
    rows = []
    for pair, packet, spec, ref in pairs:
        if pair["width"] != "2":
            continue
        label = f"{pair['label']}/{pair['candidate']}"
        folder = pilot / label / "2/fixed"
        progress._verify(folder, ref, pair["cap"])
        first = sealed_read(folder / "fits/model.json")["result"]
        train = packet["train"]
        if first["input_sha256"] != content_hash([packet["contract"], spec, train]):
            raise ValueError("Unbound training inputs")
        key = content_hash([plan["artifact_sha256"], pair, ref, first])
        call = partial(_compare, spec, train, first, label)
        trial = checkpoint(out, label, key, call)
        rows.append({"label": label, **trial})
    trials = [r["decisions"] for r in rows if "decisions" in r]
    checks = {
        k: [d[k] for d in trials if k in d]
        for k in ("block", "local_box", "unrestricted")
    }
    return sealed_write(
        out / "summary.json",
        {
            "training_only": True,
            "plan": plan["artifact_sha256"],
            "unsupported": unsupported,
            "count": len(rows),
            "comparable": len(trials),
            "rows": rows,
            "trials": {k: len(ds) for k, ds in checks.items()},
            "excluded": {
                k: sum(d["nmse"]["exclude"] for d in ds) for k, ds in checks.items()
            },
            "protected_excluded": sum(
                v["protected"]["exclude"] for d in trials for v in d.values()
            ),
        },
    )
