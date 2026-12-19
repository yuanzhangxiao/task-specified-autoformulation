"""Can uninterrupted solves reproduce earlier successful endpoints under tighter caps?

Use the same training-only winners and caps as stress_adaptive_allocations.
No model is selected. Earlier parameters are read only to verify the new solves.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import adaptive_fitting
from autoformalism.research import candidate_fitting as fitting
from autoformalism.staged_topology import content_hash
from scripts import stress_adaptive_allocations as study


def solve(packet: dict, spec: dict, cap: int) -> dict:
    """Run the two original starts, spending only their remainder on protection."""
    contract, train = packet["contract"], packet["train"]
    support = fitting.analyze_support(contract, spec, train)
    if (
        cap < 12
        or packet["blockers"]
        or support["missing_inputs"]
        or support["missing"]
        or study.panel.search.engine.integrated_roster.forbidden_uses(contract, spec)
    ):
        raise ValueError("Require a screened finalist and positive budget")
    engine = fitting._Engine(contract, spec, train, support, 100)
    engine.guarded = True
    limit = cap // 2
    attempts = fitting._pooled(engine, limit)
    left = adaptive_fitting.remaining(attempts, limit, 2)
    agreement = fitting._agreement(attempts, 2)
    good = [a for a in attempts if "report" in a]
    protected = False
    if agreement:
        anchor = min(good, key=fitting._rank)["report"]
        protected = bool(
            anchor["points"]
            or anchor["contrasts"]["strongest_rare_mismatch"]
            or any(a["interval"]["reasons"] for a in good)
        )
        if protected:
            trials = (
                fitting._refit(
                    engine, good, anchor, support["rare_events"], limit, allowances=left
                )
                if min(left)
                else []
            )
            attempts.extend(trials)
            agreement = fitting._agreement(trials, 2)
    return {
        "cap": cap,
        "protected": protected,
        "stage_agreement": agreement,
        "unspent": adaptive_fitting.remaining(attempts, limit, 2),
        "attempts": attempts,
    }


def compare(result: dict, baseline: dict, expected: dict) -> dict:
    """Match every start, stage, parameter, charge, stop and finer-grid report."""
    if (
        expected["fit_sha256"] != content_hash(baseline)
        or not expected["eligible"]
        or expected["recovery"] != "skipped"
        or not baseline["numerical_agreement"]
    ):
        raise ValueError("Require an authenticated original winner without retry")
    before = baseline["attempts"]

    # Point error is added only at subsequent ranking. Neither run ranks here.
    def key(a: dict) -> str:
        report = {k: v for k, v in a.get("report", {}).items() if k != "point_error"}
        return content_hash(a | {"report": report})

    after = result["attempts"]
    cap = result["cap"] // 2
    left = adaptive_fitting.remaining(after, cap, 2)
    if left != result["unspent"]:
        raise ValueError("Changed remaining allowance")
    return {
        "match": result["stage_agreement"]
        and list(map(key, before)) == list(map(key, after)),
        "stage_agreement": result["stage_agreement"],
        "calls": [cap - n for n in left],
        "remaining": left,
    }


def run(source: Path, stress: Path, out: Path) -> dict:
    """Bind all 22 probes to the earlier paired allocation audit."""
    for root in (source, stress):
        x, y = root.resolve(), out.resolve()
        if x.is_relative_to(y) or y.is_relative_to(x):
            raise ValueError("Keep diagnostic outputs separate")
    prior = study.run(source, stress)
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            {
                "training_only": True,
                "prior": prior["artifact_sha256"],
                "launcher": content_hash(Path(__file__).read_text()),
                "no_retry": True,
            },
        )
        rows = {}
        for label, item in prior["results"].items():
            winner = item["parent"]
            if winner is None:
                continue
            folder = source / label
            packet = sealed_read(folder / "pool.json")["result"]
            spec = study.panel.search._entries(packet)[winner]["spec"]
            if item["spec_sha256"] != content_hash(spec):
                raise ValueError("Changed winner")
            fits = {}
            for width, pair in item["fits"].items():
                cap = pair["control"]["cap"]
                fits[width] = study.panel.search.storage.checkpoint(
                    out / label,
                    width,
                    content_hash(
                        [
                            plan["artifact_sha256"],
                            label,
                            width,
                            cap,
                            spec,
                            packet["data"],
                        ]
                    ),
                    partial(solve, packet, spec, cap),
                )
            old = sealed_read(folder / "summary.json")["arms"]["2"]["stages"][-1]
            path = folder / "receipts" / f"{winner}-deep-{old['cap_each']}"
            baseline = sealed_read(path / "fits/model.json")["result"]
            rows[label] = {
                w: compare(f, baseline, old["records"][winner]) for w, f in fits.items()
            }
            print(label, rows[label], flush=True)
        return sealed_write(
            out / "summary.json", {"plan": plan["artifact_sha256"], "results": rows}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "stress", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.source, args.stress, args.out)["artifact_sha256"])
