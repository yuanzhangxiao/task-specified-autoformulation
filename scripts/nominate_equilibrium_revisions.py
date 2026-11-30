"""Screen eligible equations from a graph and parent training forecasts in JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.equilibrium_graph import graph_from_candidate
from autoformalism.research.equilibrium_nomination import nominate_equations


def run(packet: dict, destination: Path) -> dict:
    """Save a deterministic nomination receipt bound to its input."""
    if ("graph" in packet) == ("candidate" in packet):
        raise ValueError("Specify exactly one graph or candidate")
    if "candidate" in packet:
        if not isinstance(packet.get("metadata"), dict):
            raise ValueError("An archived candidate requires public channel metadata")
        graph = graph_from_candidate(packet["candidate"], **packet["metadata"])
    else:
        if "metadata" in packet or "context" in packet:
            raise ValueError("Channel metadata accompanies the archived candidate")
        graph = packet["graph"]
    nominations = nominate_equations(
        graph,
        packet["events"],
        tolerances=packet.get("tolerances"),
        relative_tolerance=packet.get("relative_tolerance", 0.05),
    )
    receipt = {"input_sha256": content_sha256(packet), "targets": nominations}
    if "context" in packet:
        from autoformalism.research.equilibrium_candidates import materialize_nominated

        receipt["candidates"] = materialize_nominated(
            packet["candidate"], packet["metadata"], nominations, packet["context"]
        )
    return sealed_write(destination, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.packet.read_text()), args.destination)
    print(result["artifact_sha256"])
