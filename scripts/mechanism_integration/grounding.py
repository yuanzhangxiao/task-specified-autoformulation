"""Audit the full study using additional public measurements after selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import fit_panel
from scripts.model_discovery import explain, inputs, sensors
from scripts.verification_feedback import revise

from . import pools, prepare, registry


def paired(cases: dict, panel: dict) -> dict:
    """Match enrollment fields only. The audited packets must still match exactly."""
    by_system = {}
    for token, row in panel.items():
        if (
            row["tier"] != "easy"
            or row["law"] != "canonical"
            or row["naming"] != "named"
            or row["stride"] != 1
            or row["percent"] != 0
            or row["replicate"] != 0
        ):
            continue
        s = row["system"]
        if s in by_system:
            raise ValueError("Ambiguous extra measurement panel")
        by_system[s] = (token, row["files"])
    systems = [e["system"] for e in cases.values()]
    if set(systems) != set(by_system) or len(systems) != len(by_system):
        raise ValueError("Require one extra view per studied system")
    return {k: by_system[e["system"]] for k, e in cases.items()}


def run(
    root: Path, pin: str, public: Path, readings: Path, *, verify: bool = False
) -> str:
    """Seal the whole interpretation roster before opening the extra channels."""
    cases, _ = registry.models(root, pin)
    fits = ids.read(root / "training/lock.json", pin)["cases"]
    jobs = sorted((k, m) for k in cases for m in prepare.CONDITIONS)
    if verify:
        jobs.reverse()
    folder = root / "physical"
    with _lock(folder):
        interpretations = {}
        for k, m in jobs:
            data, req = prepare.paths(root / "entry", k, m)
            saved = pools.location(root / "training", m, k)
            interpretations[f"{m}/{k}"] = explain.run(
                data, req, saved, fits[m][k], verify=verify
            )
        origin = revise.record(
            folder,
            "interpretations",
            {
                "selection": pin,
                "mapping": interpretations,
                "implementation": ids.sha(Path(__file__)),
            },
            verify,
        )
        print("interpretations", origin, flush=True)
        extra = paired(cases, fit_panel.design(public))
        library = prepare.readings(readings)
        outcomes = {}
        for k, m in jobs:
            token, files = extra[k]
            packet = public / "packets" / token
            code = files["proposer_prompt.txt"][:16]
            if inputs.files(packet) != files or code not in library:
                raise ValueError("Different extra panel or reading")
            data, req = prepare.paths(root / "entry", k, m)
            saved = pools.location(root / "training", m, k)
            dest = pools.location(folder, m, k)
            label = f"{m}/{k}"
            tag = sensors.run(
                data, req, saved, fits[m][k], packet, library[code], dest, verify=verify
            )
            if (
                ids.read(dest / "sensors.json", tag)["interpretation"]
                != interpretations[label]
            ):
                raise ValueError("Changed participant mapping")
            print(label, token, tag, flush=True)
            outcomes[label] = tag
        return revise.record(
            folder,
            "manifest",
            {
                "interpretations": origin,
                "mapping": outcomes,
                "selection": pin,
                "method": sensors.sources(),
                "extra_design": fit_panel.DESIGN,
            },
            verify,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pin", "public", "readings"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))
