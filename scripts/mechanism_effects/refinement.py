"""Secondary positive-dose check, leaving the first check and tolerances fixed.

Use one finer power ratio and eliminate the quadratic term as well. Compare
successive estimates before looking at any analytic sensitivities. A disagreement
in the first experiment cannot be converted into a confirmation by this one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, perturb, traces, variations


def refine(run):
    """Extrapolate three successive doses to zero and replicate with a fourth."""
    history = []
    last = []
    for power in range(10, 33, 2):
        h = 2.0**-power
        row = [run(h)]
        if not all(np.isfinite(e).all() for e in row[0].values()):
            history.append({"h": h, "unavailable": True})
            last = []
            continue
        for j in range(min(2, len(last))):
            scale = 4 ** (j + 1)
            row.append(
                {
                    name: (scale * row[j][name] - last[j][name]) / (scale - 1)
                    for name in perturb.OUTPUTS
                }
            )
        if len(last) == 3:
            residuals = perturb.relative(row[-1], last[-1])
            history.append({"h": h, "repeat": residuals})
            if all(np.isfinite(v) and v <= perturb.STABLE for v in residuals.values()):
                return row[-1], history
        last = row
    return None, history


def compare(s, steps):
    """Determine the step without the reference. Then test the same six signals."""
    answer, history = refine(perturb.copies(s, steps))
    if answer is None:
        return {"outcome": "unresolved", "history": history}
    reference = variations.integrate(s, steps)
    expected = {k: getattr(reference, k)[:, :, : len(s.delta)] for k in perturb.OUTPUTS}
    errors = perturb.relative(answer, expected)
    ok = all(np.isfinite(x) and x <= perturb.AGREEMENT for x in errors.values())
    return {
        "outcome": "agree" if ok else "disagree",
        "history": history,
        "errors": errors,
    }


def generate(
    base: Path, archive: Path, folder: Path, full: str, panel: str, *, verify=False
):
    """Repeat the secondary procedure for the entire original fixed review panel."""
    roster = cohort.load(base, archive)
    data = cohort.read(folder / "study", full, roster)
    earlier = ids.read(folder / "traces/manifest.json", panel)["tasks"]
    if earlier.keys() != roster.keys():
        raise ValueError("Wrong roster")
    out = folder / "refinement"
    with _lock(out):
        method = ids.write(
            out / "method.json",
            {
                "full": full,
                "traces": panel,
                "supplementary": True,
                "source": ids.sha(Path(__file__)),
                "displacement": ids.sha(Path(perturb.__file__)),
            },
        )[ids.DIGEST]
        tasks = {}
        for key in sorted(roster, reverse=verify):
            group = roster[key]
            if group.labels.keys() != earlier[key].keys():
                raise ValueError("Wrong panel")
            tasks[key] = {}
            for slot in sorted(group.labels, reverse=verify):
                ref = earlier[key][slot]
                main = traces.item(folder / "traces", ref)["check"]
                ticket = {
                    "method": method,
                    "case": key,
                    "slot": slot,
                    "original": ref["digest"],
                }
                steps = data[key][slot]["steps"]
                receipt = cohort.receipt(
                    out / "records",
                    ticket,
                    lambda g=group, st=steps, name=slot: compare(g.build(name)[0], st),
                    verify=verify,
                )
                secondary = receipt["computed"]
                tasks[key][slot] = {
                    "primary": main["outcome"],
                    "secondary": secondary,
                    "receipt": receipt[ids.DIGEST],
                }
                print(key, slot, main["outcome"], secondary["outcome"], flush=True)
        return ids.write(out / "manifest.json", {"method": method, "tasks": tasks})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("full")
    p.add_argument("panel")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        generate(
            args.base,
            args.archive,
            args.folder,
            args.full,
            args.panel,
            verify=args.verify,
        )[ids.DIGEST]
    )
