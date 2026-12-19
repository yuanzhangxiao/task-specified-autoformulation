"""Refit the narrow search's winners under historical tighter finalist budgets.

Use training packets only. This conditional diagnostic never reranks a roster
or issues a forecast. Both fitters get the identical declared starting model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import adaptive_fitting
from autoformalism.staged_topology import content_hash
from scripts import assess_breadth_panel as panel
from scripts import run_adaptive_rehearsal as paired

WIDTHS = ("12", "24")


def compare(out: Path, packet: dict, arms: dict, identity: str) -> dict:
    """Check original controls against their archived receipts at each cap."""
    base = arms["2"]
    winner = base["winner"]
    if winner is None:
        return {"parent": None}
    spec = panel.search._entries(packet)[winner]["spec"]
    rows = {}
    for width in WIDTHS:
        stage = arms[width]["stages"][-1]
        if base["evaluated"][winner] != arms[width]["evaluated"][winner]:
            raise ValueError("Changed parent equation or repair")
        reference = stage["records"].get(winner)
        if not reference:
            raise ValueError("Missing paired control at the finalist stage")
        cap = stage["cap_each"]
        outcomes = {}
        for mode in paired.ARMS:
            pin = content_hash([identity, mode, winner, width, cap])
            with paired.mode(mode):
                result = panel.search.gates.deep(
                    out / width / mode, packet, spec, cap, pin
                )
            if mode == "control" and result != reference:
                raise ValueError(
                    "Ordinary fit did not reproduce the registered control"
                )
            outcomes[mode] = result
        rows[width] = outcomes
    return {"parent": winner, "spec_sha256": content_hash(spec), "fits": rows}


def run(source: Path, out: Path) -> dict:
    """Use the training lock and every eligible winner without opening any scores."""
    if any(
        a.resolve().is_relative_to(b.resolve())
        for a, b in ((source, out), (out, source))
    ):
        raise ValueError("Separate the original search and the stress test")
    prior = sealed_read(source / "plan.json")
    lock = sealed_read(source / "locked.json")
    if (
        lock["plan"] != prior["artifact_sha256"]
        or prior["policy"] != panel.experiment.POLICY
        or set(lock["choices"]) != set(prior["source"]["labels"])
    ):
        raise ValueError("Unbound training cohort")
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            {
                "lock": lock["artifact_sha256"],
                "widths": list(WIDTHS),
                "code": panel.experiment.identity(),
                "launcher": content_hash(Path(__file__).read_text()),
                "adaptive": adaptive_fitting.POLICY,
            },
        )
        results = {}
        for label, digest in lock["choices"].items():
            record = sealed_read(source / label / "summary.json")
            packet = sealed_read(source / label / "pool.json")["result"]
            key = content_hash([lock["plan"], label, packet["data"]])
            if (
                record["artifact_sha256"] != digest
                or record["label"] != label
                or record["plan"] != lock["plan"]
                or record["packet"] != content_hash([key, packet])
                or content_hash(packet["train"]) != packet["data"]["fold_sha256"]
            ):
                raise ValueError("Unbound fitting packet")
            for width in ("2", *WIDTHS):
                panel._account(record["arms"][width], width, packet["pool"])
            result = compare(
                out / label,
                packet,
                record["arms"],
                content_hash([plan["artifact_sha256"], digest]),
            )
            print(label, result["parent"], flush=True)
            results[label] = result
        return sealed_write(
            out / "summary.json",
            {
                "training_only": True,
                "plan": plan["artifact_sha256"],
                "results": results,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.source, args.out)["artifact_sha256"])
