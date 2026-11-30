"""Check which historical T2 edits the portable training rule would nominate."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.equilibrium_nomination import nominate_equations
from scripts import run_t2_sequence_revision as sequence


def run(basal: Path, prior: Path, dest: Path) -> dict:
    """Apply the same training screen at three archived endpoints."""
    paths = {
        "zero": basal / "deployment/parent/model.json",
        "fixed": basal / "deployment/basal/model.json",
        "modulated": prior / "fixed-gain/model.json",
    }
    models = {kind: sealed_read(path) for kind, path in paths.items()}
    indexed = sequence.base.load_rows()
    rows = [indexed[key] for key in sorted(indexed)]
    template = sequence.evidence(models["modulated"]["endpoint"], rows)
    families = {
        "zero": "recovery",
        "fixed": "basal",
        "modulated": "glucose_suppression",
    }
    results = {}
    for kind, record in models.items():
        endpoint = record["endpoint"]
        if (
            set(endpoint["fit_ids"]) != indexed.keys()
            or not endpoint["qualified"]
            or endpoint["family"] != families[kind]
        ):
            raise ValueError("Require the qualified full-training historical family")
        graph = sequence.t2_graph()
        # These are the operators already present in each exported graph.
        graph["I"]["active"] = kind
        if kind == "fixed":
            graph["I"]["fixed_level"] = endpoint["basal_level"]
        events = template
        if kind != "modulated":
            events = [
                event
                | {
                    "predicted": sequence.base.basal.predict(
                        endpoint, sequence.forecast_inputs(row)
                    )
                }
                for event, row in zip(template, rows, strict=True)
            ]
        results[kind] = {
            "source_model": record["artifact_sha256"],
            "targets": nominate_equations(
                graph, events, tolerances={"I": sequence.TOLERANCE}
            ),
        }
    return sealed_write(
        dest,
        {
            "protocol": "replay-equilibrium-nominations-1",
            "training_ids": sorted(indexed),
            "parents": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basal", type=Path, default=sequence.metrics.DEFAULT)
    parser.add_argument("--prior", type=Path, default=sequence.prior.trial.DEFAULT)
    parser.add_argument(
        "--output", type=Path, default=sequence.DEFAULT / "lineage.json"
    )
    args = parser.parse_args()
    print(run(args.basal, args.prior, args.output)["artifact_sha256"])
