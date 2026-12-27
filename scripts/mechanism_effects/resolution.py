"""Report an extra grid check on every initially unresolved fit, without regrading."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, measure, variations


def check(s, domain, original):
    """Double twice and keep both discrepancies regardless of the first result."""
    n = original["steps"]
    coarse = variations.integrate(s, n)
    tests = []
    for k in (2 * n, 4 * n):
        fine = variations.integrate(s, k)
        delta = max(
            float(measure.changes(getattr(coarse, x), getattr(fine, x)).max())
            for x in ("predictions", *measure.OBSERVED, *measure.RELEASED)
        )
        pair = measure.Pair(coarse, fine, original["training"], k, delta)
        fields = measure.report(s, pair, domain)
        tests.append(
            {
                "steps": k,
                "mesh": delta,
                "pairs": [
                    {
                        "source": p["source"],
                        "target": p["target"],
                        "results": {
                            a: v["direction"] for a, v in p["measurements"].items()
                        },
                    }
                    for p in fields["pairs"]
                ],
            }
        )
        coarse = fine
    return tests


def run(base, archive, folder, full, *, verify=False):
    roster = cohort.load(base, archive)
    prior = cohort.read(folder / "study", full, roster)
    out = folder / "resolution"
    with _lock(out):
        stamp = ids.write(
            out / "method.json", {"full": full, "source": ids.sha(Path(__file__))}
        )[ids.DIGEST]
        results = {}
        for k, g in sorted(roster.items(), reverse=verify):
            for slot, item in sorted(prior[k].items(), reverse=verify):
                if item.get("max_discrepancy", 0) <= measure.MESH:
                    continue
                ticket = {"method": stamp, "key": k, "slot": slot}
                r = cohort.receipt(
                    out / "items",
                    ticket,
                    lambda group=g, t=slot, x=item: check(*group.build(t)[:2], x),
                    verify=verify,
                )
                results.setdefault(k, {})[slot] = r["computed"]
                print(k, slot, [v["mesh"] for v in r["computed"]], flush=True)
        return ids.write(out / "manifest.json", {"method": stamp, "tasks": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("full")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(
        run(args.base, args.archive, args.folder, args.full, verify=args.verify)[
            ids.DIGEST
        ]
    )
