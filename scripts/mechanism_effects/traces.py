"""Fixed-panel trajectories and an independent finite displacement test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, measure, perturb, variations


def summarize(s, fine):
    """Store in sample order, including the right-limit derivative at preparation."""
    fields = {k: getattr(fine, k) for k in (*measure.OBSERVED, *measure.RELEASED)}
    index = np.arange(len(s.delta))
    pieces = np.split(index, s.reset[1:])
    times = np.concatenate(
        [np.r_[len(index) + i, part] for i, part in enumerate(pieces)]
    )
    rows = []
    for i, source in enumerate(s.sources):
        for j, target in enumerate(s.y):
            signals = {k: fields[k][j, i, times].tolist() for k in measure.OBSERVED}
            if i >= s.measured:
                signals.update(
                    {
                        k: fields[k][j, i - s.measured, times].tolist()
                        for k in measure.RELEASED
                    }
                )
            rows.append({"source": source, "target": target, "series": signals})
    return {"sizes": (s.sizes + 1).tolist(), "rows": rows}


def confirmation(group, slot, stats):
    if stats["status"] != "computed":
        return {"outcome": "unavailable"}
    s, _bound, _ = group.build(slot)
    fine = variations.integrate(s, stats["steps"])
    trace = summarize(s, fine)
    check = perturb.check(s, stats["steps"], fine)
    return {"trace": trace, "check": check}


def generate(base, archive, folder, pin, *, verify=False):
    groups = cohort.load(base, archive)
    source = folder / "study"
    panel = ids.read(source / "panel.json", pin)
    if (
        not panel["panel"]
        or panel["tasks"].keys() != groups.keys()
        or panel["plan"] != ids.content_hash(cohort.plan())
    ):
        raise ValueError("Different panel or method")
    out = folder / "traces"
    manifest = {}
    with _lock(out):
        method = ids.write(
            out / "method.json",
            {
                "panel": pin,
                "displacement": ids.sha(Path(perturb.__file__)),
                "source": ids.sha(Path(__file__)),
            },
        )[ids.DIGEST]
        for key in sorted(groups, reverse=verify):
            group = groups[key]
            if group.labels.keys() != panel["tasks"][key].keys():
                raise ValueError("Incomplete anonymous panel")
            manifest[key] = {}
            for slot in sorted(group.labels, reverse=verify):
                data = {
                    "plan": panel["plan"],
                    "case": key,
                    "slot": slot,
                    "study": group.old[ids.DIGEST],
                    "data": group.case.binding,
                }
                name = ids.content_hash(data) + ".json"
                ref = panel["tasks"][key][slot]
                recorded = ids.read(source / "receipts" / name, ref)
                if recorded["ticket"] != data:
                    raise ValueError("Wrong fitted receipt")
                ticket = {"method": method, "receipt": ref, "model": group.labels[slot]}
                row = cohort.receipt(
                    out / "records",
                    ticket,
                    lambda g=group, k=slot, r=recorded: confirmation(
                        g, k, r["computed"]
                    ),
                    verify=verify,
                )
                manifest[key][slot] = {"ticket": ticket, "digest": row[ids.DIGEST]}
                print(
                    key,
                    slot,
                    row["computed"].get("check", {}).get("outcome"),
                    flush=True,
                )
        return ids.write(out / "manifest.json", {"method": method, "tasks": manifest})


def item(folder, entry):
    path = folder / "records" / (ids.content_hash(entry["ticket"]) + ".json")
    row = ids.read(path, entry["digest"])
    if row["ticket"] != entry["ticket"]:
        raise ValueError("Trace reference differs")
    return row["computed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("pin")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        generate(args.base, args.archive, args.folder, args.pin, verify=args.verify)[
            ids.DIGEST
        ]
    )
