"""Recover only failed sum checks, leaving every original receipt untouched."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, measure, partition, precision, routes, variations


def flagged(record):
    return record["status"] == "unresolved" and record["reason"] == "nonadditive"


def repeat(s, bound, steps, keep):
    """Check high-precision reconstruction against the separately integrated level."""
    model = routes.lift(s)
    cert = routes.certify(s, model, bound)
    low = precision.integrate(s, steps // 2)
    high = precision.integrate(s, steps)
    direct = variations.integrate(s, steps)
    diff = max(
        float(measure.changes(high[k], v).max())
        for k, v in (
            ("full", direct.free),
            ("internal", direct.contrast),
            ("bypass", direct.frozen),
        )
    )
    if not np.isfinite(diff) or diff > measure.MESH:
        return {"status": "unresolved", "reason": "nonadditive"}
    rows = []
    for i, u in enumerate(s.u):
        for j, y in enumerate(s.y):
            stats = {}
            for k in routes.PICKS:
                stat = measure.summary(low[k][j, i], high[k][j, i], s.sizes)
                for test in ("bound", "kernel", "step"):
                    info = cert[u, y][k].get(test)
                    if info is not None:
                        measure._match(
                            info if test == "bound" else info["global"], stat
                        )
                stats[k] = stat
            total = high["full"][j, i]
            scale = sum(np.abs(high[k][j, i]) for k in routes.PARTS)
            ratio = float(np.max(scale / np.maximum(1.0, np.abs(total))))
            entry = {
                "source": u,
                "target": y,
                "stats": stats,
                "certificates": cert[u, y],
                "cancellation": ratio,
            }
            if keep:
                entry["series"] = {
                    k: high[k][j, i, : s.sizes.sum()].tolist() for k in routes.PARTS
                }
            rows.append(entry)
    return {"status": "computed", "rows": rows, "max_sum_error": diff}


def extract(group, slot, steps):
    s, bound, _ = group.build(slot)
    try:
        return repeat(s, bound, steps, slot in group.labels)
    except ArithmeticError as exc:
        return {"status": "unresolved", "reason": str(exc)}


def method(pin):
    return {
        "previous": pin,
        "recheck": ids.sha(Path(__file__)),
        "arithmetic": ids.sha(Path(precision.__file__)),
        "decimal_digits": precision.DIGITS,
    }


def entries(parts):
    return sorted(
        (k, t) for k, block in parts.items() for t, r in block.items() if flagged(r)
    )


def run(base, archive, folder, full, pin, *, verify=False):
    roster = cohort.load(base, archive)
    prior = cohort.read(folder / "study", full, roster)
    parts = partition.load(folder / "routes", full, pin, roster)
    out = folder / "stability"
    with _lock(out):
        stamp = ids.write(out / "method.json", method(pin))[ids.DIGEST]
        results = []
        for k, t in sorted(entries(parts), reverse=verify):
            ticket = {"method": stamp, "key": k, "slot": t}
            r = cohort.receipt(
                out / "items",
                ticket,
                lambda g=roster[k], slot=t, n=prior[k][t]["steps"]: extract(g, slot, n),
                verify=verify,
            )
            results.append(ticket | {"digest": r[ids.DIGEST]})
            print(
                k,
                t,
                r["computed"]["status"],
                r["computed"].get("max_sum_error"),
                flush=True,
            )
        if stamp != ids.content_hash(method(pin)):
            raise ValueError("Bound method changed")
        return ids.write(
            out / "manifest.json",
            {
                "method": stamp,
                "items": sorted(results, key=lambda v: (v["key"], v["slot"])),
            },
        )


def read(folder, original_pin, pin, parts):
    manifest = ids.read(folder / "manifest.json", pin)
    prev = entries(parts)
    stamp = ids.content_hash(method(original_pin))
    ids_list = [(row["key"], row["slot"]) for row in manifest["items"]]
    if ids_list != prev or manifest["method"] != stamp:
        raise ValueError("Incomplete or altered recheck")
    out = {}
    for entry in manifest["items"]:
        k, t = entry["key"], entry["slot"]
        ticket = {"method": stamp, "key": k, "slot": t}
        path = folder / "items" / (ids.content_hash(ticket) + ".json")
        r = ids.read(path, entry["digest"])
        if r["ticket"] != ticket:
            raise ValueError("Recheck identity mismatch")
        out[k, t] = r["computed"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("full")
    p.add_argument("routes")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        run(
            args.base,
            args.archive,
            args.folder,
            args.full,
            args.routes,
            verify=args.verify,
        )[ids.DIGEST]
    )
