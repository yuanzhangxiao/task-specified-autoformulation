"""Choose comparisons on training inputs, then evaluate them against a separate lock."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import probe_readings, probes
from scripts.verification_feedback import revise

from . import pools


def run(
    root: Path, pin: str, *, sensors: str | None = None, verify: bool = False
) -> str:
    """Each invocation runs only one side of the information boundary."""
    dest = root / "measurements"
    public = root / "physical"
    designs = ids.read(dest / "designs.json", pin) if sensors else None
    interpretation = designs["interpretations"] if designs else pin
    dossiers = ids.read(public / "interpretations.json", interpretation)
    roster = ids.read(root / "training/lock.json", dossiers["selection"])["cases"]
    keys = sorted(set().union(*(d.keys() for d in roster.values())), reverse=verify)
    members = {f"{m}/{k}" for m in roster for k in keys}
    if (
        not keys
        or set(dossiers["mapping"]) != members
        or any(d.keys() != set(keys) for d in roster.values())
    ):
        raise ValueError("Incomplete interpretation roster")
    metadata = {"interpretations": interpretation, "method": ids.sha(Path(__file__))}
    if designs:
        panel = ids.read(public / "manifest.json", sensors)
        if (
            panel["interpretations"] != interpretation
            or set(panel["mapping"]) != members
            or set(designs["mapping"]) != set(keys)
            or designs["method"] != metadata["method"]
        ):
            raise ValueError("Different measurement registry")
        metadata.update(sensors=sensors, designs=pin)
    outcomes = {}
    with _lock(dest):
        for k in keys:
            if designs:
                audits = [
                    (pools.location(public, m, k), panel["mapping"][f"{m}/{k}"])
                    for m in roster
                ]
                tag = probe_readings.run(
                    dest / k, designs["mapping"][k], audits, verify=verify
                )
            else:
                sources = [
                    (
                        pools.location(root / "training", m, k),
                        dossiers["mapping"][f"{m}/{k}"],
                    )
                    for m in roster
                ]
                tag = probes.run(
                    root / "entry/inputs" / k, sources, dest / k, verify=verify
                )
            outcomes[k] = tag
            print(k, tag, flush=True)
        return revise.record(
            dest,
            "outcomes" if designs else "designs",
            metadata | {"mapping": outcomes},
            verify,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--sensors")
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))
