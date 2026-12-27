"""Post-decision control for the meaning of a signed hidden coordinate.

Measure sensitivity of the positive, returning-leg question. This analysis is
descriptive, cannot create a new authority to reverse a physical stock, and
is not a source of votes or a new interpretation of any requirement.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import cohort
from scripts.mechanism_scope import admission

from . import library, orientation, study, sweep


def method(assessment, manifest):
    return {
        "assessment": assessment,
        "probes": manifest,
        "source": ids.sha(Path(__file__)),
        "analysis": ids.sha(Path(orientation.__file__)),
        "code": ids.content_hash(library.method()),
        "directions": sorted(admission.RETURN),
        "move": "signed_only",
    }


def observation(bundle: library.Training, slot: str, probes: dict):
    g = bundle.group
    case = g.case
    if slot == "parent":
        return {"type": "inherited"}
    if "model" not in g.fits[slot]["option"]:
        return {"type": "algebraic"}
    m, _ = bundle.archived(slot, case.brief, case.rows, case.data, set())
    flow = m.flow
    indices = {i for i, v in enumerate(flow.hidden) if v == "signed"}
    free = {flow.z[i] for i in indices}
    reflected = orientation.reflect(m.profile, free)
    results = {}
    for target in sorted(case.brief.y):
        if reflected.loop(target) != m.profile.loop(target):
            raise ValueError("Changed polarity of a complete cycle")
        for kind in sorted(admission.RETURN):
            code = f"{target}/{target}/{kind}"
            ref = probes["questions"][code]["effects"]
            scope = orientation.range_of_return(m.profile, free, target, kind)
            other = admission.route(reflected, kind, target, target)["status"]
            if scope["original"] != ref["status"] or other not in scope["possible"]:
                raise ValueError("Sign audit disagrees with a stored route test")
            results[code] = scope | {"simultaneous": other}
    evidence = {"type": "differential", "responses": results, "reflected": sorted(free)}
    if indices:
        system = g.build(slot)[0]
        if system.z != len(flow.z):
            raise ValueError("Changed internal dimensions")
        evidence["numerical"] = orientation.check(system, indices, m.effects["steps"])
    return evidence


def summarize(items: dict, rows: dict):
    if items.keys() != rows.keys():
        raise ValueError("Lost training system")
    totals = Counter()
    magnitudes = Counter()
    results = Counter()
    for k, task in items.items():
        main = task["selection"]["effects"]
        if task["models"].keys() != rows[k].keys():
            raise ValueError("Different collection of fits")
        for slot, x in task["models"].items():
            entry = rows[k][slot]
            totals[entry["type"]] += 1
            if "numerical" in entry:
                witness = entry["numerical"]
                totals["reintegrated"] += 1
                totals["discrepancies"] += int(not witness["match"])
                for name, value in witness["errors"].items():
                    magnitudes[name] = max(magnitudes[name], value)
            for name, r in entry.get("responses", {}).items():
                if name.endswith("/inhibitory_return"):
                    totals["hypothetical"] += 1
                    totals["hypothetical_sensitive"] += int(r["sensitive"])
            for c in x["cases"]["effects"]["checks"]:
                if c["kind"] not in admission.RETURN:
                    continue
                if entry["type"] != "differential":
                    totals["unassessed_binding"] += 1
                    continue
                code = "/".join(c[a] for a in ("source", "target", "kind"))
                rec = entry["responses"][code]
                if rec["original"] != c["positive"]["status"]:
                    raise ValueError("Different returning-leg assessment")
                results[
                    rec["original"] + ("_sensitive" if rec["sensitive"] else "_stable")
                ] += 1
                for prefix, keep in [
                    ("binding", True),
                    ("in_pool", slot in main["qualified"]),
                    ("in_band", slot in main["band"]),
                    ("selected", slot == task["original"]),
                ]:
                    if keep:
                        totals[prefix] += 1
                        totals[prefix + "_sensitive"] += int(rec["sensitive"])
    return {
        "counts": dict(totals),
        "binding": dict(results),
        "max_discrepancy": dict(magnitudes),
    }


def run(base, folder, assessment, manifest, *, verify=False):
    items = study.restore(folder, assessment)[0]
    probes = sweep.read(folder, assessment, manifest, items)
    cases = library.load(base, base / study.SCOPE, base / study.EFFECTS)
    if cases.keys() != items.keys():
        raise ValueError("Wrong roster")
    dest = folder / "axes"
    with _lock(dest):
        ticket = method(assessment, manifest)
        pin = ids.write(dest / "method.json", ticket)[ids.DIGEST]
        rows, checks = {}, {}
        for k in sorted(items, reverse=verify):
            entry = cases[k]
            checks[k], rows[k] = {}, {}
            for slot in sorted(items[k]["models"], reverse=verify):
                ref = {"key": k, "slot": slot, "method": pin}
                file = dest / "runs" / (ids.content_hash(ref) + ".json")
                if verify and not file.exists():
                    raise ValueError("Missing orientation receipt")
                r = cohort.receipt(
                    dest / "runs",
                    ref,
                    lambda t=slot, g=entry, h=probes[k]: observation(g, t, h[t]),
                    verify=verify,
                )
                rows[k][slot] = r["computed"]
                checks[k][slot] = r[ids.DIGEST]
            print(k, len(checks[k]), flush=True)
        if method(assessment, manifest) != ticket:
            raise ValueError("Orientation calculation changed")
        summary = summarize(items, rows)
        print(summary, flush=True)
        return ids.write(
            dest / "manifest.json", {"method": pin, "runs": checks, "summary": summary}
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("assessment")
    cli.add_argument("manifest")
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))
