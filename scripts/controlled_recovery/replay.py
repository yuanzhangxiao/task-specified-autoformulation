"""Recheck previously released equations on their own public training rows."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.feedback_paths import behavior, fit, graph, integrate, public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import basis, flow_solve
from scripts.graph_release.release import read_json
from scripts.hypothesis_selection import episodes

from . import assess, contrasts


def training(pilot: Path, token: str, files: dict) -> list[dict]:
    """Use the training packet and its noise declaration only."""
    folder = pilot / "intake" / token
    for name in ("train.json", "observation.json"):
        if ids.sha(folder / name) != files[name]:
            raise ValueError("Changed training packet")
    noise = read_seal(folder / "observation.json")
    raw = read_seal(folder / "train.json")
    if raw["name"] != "train" or not raw["rows"]:
        raise ValueError("Expected a nonempty training split")
    if noise["percent"] != 0 or noise["post_start_errors"] != "none":
        raise ValueError("Only noiseless training is supported")
    aliases = {"external_inputs": "inputs", "fixed_covariates": "covariates"}
    if any(any(k in r and v in r for k, v in aliases.items()) for r in raw["rows"]):
        raise ValueError("Ambiguous role representation")
    return [{aliases.get(k, k): v for k, v in r.items()} for r in raw["rows"]]


def inspect(brief, data, rows, record, claims) -> dict:
    """Replay the checked parameter vector once. Never select or refit."""
    if "model" not in record and "parent" in record:
        return {"status": "unresolved", "reason": "no_exported_vector"}
    model = graph.restore(brief, record["model"])
    field = integrate.Field.build(brief, model)
    states, audit = fit.check(field, data.mesh, np.asarray(record["theta"], float))
    if audit["issues"]:
        return {"status": "unresolved", "reason": "numerical_replay", "audit": audit}
    curves = data.mesh.outputs(
        states, [integrate.inputs(r) for r in rows], brief.task.names("targets")
    )
    old = episodes.inspect(brief, rows, curves)
    checks = []
    for source, target in claims:
        relevant = [
            e
            for e in old
            if (e["source"], e["target"]) == (source, target) and e["informative"]
        ]
        checks.append(
            {
                "legacy": {
                    "informative": len(relevant),
                    "reproduced": sum(bool(e["returns"]) for e in relevant),
                },
                **assess(brief, rows, curves, source, target),
            }
        )
    return {"status": "checked", "audit": audit, "checks": checks}


def _engine() -> dict:
    files = (public, behavior, episodes, integrate, graph, fit, ids, basis, flow_solve)
    return {
        "runtime": _runtime(),
        "source": _source_identity(),
        "diagnostic": {
            p.name: ids.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "replay": {m.__name__: ids.sha(Path(m.__file__)) for m in files},
    }


def run(
    dest: Path,
    *,
    pilot: Path,
    staging: str,
    readings: Path,
    reading_pin: str,
    equations: Path,
    equation_pin: str,
) -> dict:
    """Bind the inputs and executable, cache each equation and verify on resume."""
    index, briefs = public.roster(pilot, staging)
    text = ids.read(readings, reading_pin)["consensus"]
    exports = ids.read(equations, equation_pin)["tasks"]
    if set(exports) != {f"{c}/full" for c in briefs} or set(briefs) != set(text):
        raise ValueError("Inconsistent task roster")
    public_files = read_json(pilot / "intake.json")["packets"]
    with _lock(dest):
        plan = ids.write(
            dest / "plan.json",
            {
                "engine": _engine(),
                "staging": staging,
                "readings": reading_pin,
                "equations": equation_pin,
            },
        )[ids.DIGEST]
        results = {}
        for code, brief in sorted(briefs.items()):
            claims = sorted(
                {
                    (c["source"], c["target"])
                    for c in text[code]["claims"]
                    if c["kind"] == "adaptation"
                }
            )
            key = f"{code}/full"
            if not claims:
                results[key] = {"status": "no_adaptation_requirement"}
                continue
            item = exports[key]
            token = index["tasks"][key]["intake"]
            if item["packet"] != token or item["key"] != key:
                raise ValueError("Wrong training packet")
            rows = training(pilot, token, public_files[token]["files"])
            data = integrate.Data.prepare(brief, rows)
            if data.info != item["settings"]:
                raise ValueError("Changed model scales")
            results[key] = {
                "status": "applicable",
                "contrasts": [
                    p for s, t in claims for p in contrasts(brief, rows, s, t)
                ],
                "slots": {},
            }
            for slot, record in sorted(item["equations"].items()):
                binding = {"plan": plan, "key": key, "slot": slot}
                path = dest / "points" / (ids.content_hash(binding) + ".json")
                if path.is_symlink():
                    raise ValueError("Linked checkpoint")
                if path.exists():
                    entry = sealed_read(path)
                    if entry["binding"] != binding:
                        raise ValueError("Wrong checkpoint")
                else:
                    entry = ids.write(
                        path,
                        {
                            "binding": binding,
                            "result": inspect(brief, data, rows, record, claims),
                        },
                    )
                results[key]["slots"][slot] = {
                    "pin": entry[ids.DIGEST],
                    **entry["result"],
                }
        return ids.write(dest / "results.json", {"plan": plan, "tasks": results})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    for source in ("pilot", "readings", "equations"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--staging", default=public.PILOT)
    parser.add_argument("--reading-pin", required=True)
    parser.add_argument("--equation-pin", required=True)
    print(run(**vars(parser.parse_args()))[ids.DIGEST])


if __name__ == "__main__":
    main()
