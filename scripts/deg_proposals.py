"""Stage and audit isolated, schema-constrained DeGregori proposals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import prompt_20b_transport as api

ROOT = Path("output/deg-study")
AB = (
    "Construct a parsimonious ODE for competition between cells carrying a particular "
    "driver and other cells in a fixed adult blood stem-cell pool. Use the first "
    "measured frequency to forecast later frequencies, ages 55 and up. Propose a "
    "link to progression to acute myeloid leukemia. No individual measurements "
    "will be sent. A cell in a tracked lineage has descendants of the same type. "
    "Construct one expansion law and one observation law. The grammar permits "
    "a shared selection coefficient or one per common gene, and an optional "
    "shared age effect added to selection (linear, saturating sigmoid, or quadratic "
    "in scaled age). In this grammar quadratic means one squared-age term. "
    "Choose the power linking mutant fraction to the incidence rate."
)
CUE = (
    " Consider how age-dependent deterioration of the tissue microenvironment may "
    "change the relative competitive fitness of normal and mutant cells. A mutation "
    "may confer different selective advantages in young and aged tissues."
)
C = (
    "Construct a single ODE for competition between normal and mutant cells "
    "in a fixed tissue compartment with new mutations. Explain why recorded "
    "adult cancer incidence can peak then decline without an imposed age cutoff. "
    "Consider progression, tissue deterioration or diagnostic ascertainment. "
    "The grammar allows positive constant selection or a rising signed sigmoid "
    "of age. For the latter, optionally apply power-law loss of selection, "
    "exponential attenuation of diagnostic yield, or the same attenuation of "
    "turnover affecting both competition and per-cell progression. Choose a power "
    "for the attenuation or loss (ignored when absent). "
    "Pooled European diagnoses per 100000 person-years from age 25, successive "
    "five-year groups and final 85+ group, rounded: "
    "54.99 83.98 124.50 194.66 315.72 508.22 781.83 1162.64 1591.57 1884.30 "
    "2048.62 2088.42 1894.61."
)
D = (
    "Reduce a weekly stochastic stem cell simulation to a small ODE. Predict "
    "the fractions with at least one, two, three and four drivers from birth "
    "through age 100. Cells divide after random waiting times, mutate per daughter, "
    "and compete for limited capacity by relative fitness. Fitness per driver "
    "may change with age. Division intervals grow from 3 weeks to an adult plateau. "
    "Choose the least complex closure likely to retain all four trajectories "
    "under altered mutation and fitness schedules. Choose a cap on driver count "
    "(merge higher classes into it), or one Poisson mean to reconstruct all classes. "
    "Decide whether to include fitness-weighted competition and whether to keep "
    "the changing division interval."
)
FIELDS = {
    "A": {
        "competition": ["pairwise", "crowded"],
        "strata": ["common", "gene"],
        "age": ["constant", "linear", "sigmoid", "quadratic"],
        "progression": [1, 2],
    },
    "C": {
        "selection": ["fixed", "monotone"],
        "loss": ["none", "turnover", "detection", "reversal"],
        "power": [2, 4, 8],
    },
    "D": {
        "closure": ["poisson", "1", "2", "3", "4", "6", "8"],
        "cycle": ["adult", "variable"],
        "fitness": ["ignore", "include"],
    },
}


def packet(arm: str) -> dict:
    """Public mechanisms only. No observed clone, simulator or transfer results."""
    fields = FIELDS["A" if arm == "B" else arm]
    props = {
        k: {"type": "integer" if isinstance(v[0], int) else "string", "enum": v}
        for k, v in fields.items()
    }
    props["prediction"] = {"type": "string"}
    system = (
        "Use a restricted mechanistic grammar to propose one dynamical model. "
        "Your choices determine the equations fitted locally. Give one short "
        "testable prediction. No code. "
    )
    if arm in "AB":
        system += (
            "Pairwise competition is proportional to mutant times other fraction. "
            "Crowded competition includes one extra factor of the other fraction."
        )
    if arm == "C":
        system += "Fixed selection requires loss=none. Monotone allows any loss."
    task = {"A": AB, "B": AB + CUE, "C": C, "D": D}[arm]
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ],
        "schema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


def prepare(root: Path) -> dict:
    """Use paired draws for A/B and six separate draws each for C/D."""
    calls = {
        f"{label}{i + offset:02}": packet(arm)
        for arm, label, offset in [
            ("A", "p", 0),
            ("B", "e", 0),
            ("C", "p", 6),
            ("D", "e", 6),
        ]
        for i in range(6)
    }
    return api.prepare(root, calls, keep_order=True, sampling=api.worker.SAMPLING)


def proposals(root: Path) -> dict:
    """Only validated categorical tokens may reach a numerical constructor."""
    prepare(root)
    audit = api.audit(root)
    if any(v["status"] in ("pending", "reserved") for v in audit.values()):
        raise ValueError("Batch incomplete")
    models = {arm: {} for arm in "ABCD"}
    for label, data in api.responses(root).items():
        arm = ("AB" if int(label[1:]) < 6 else "CD")[int(label[0] == "e")]
        if arm == "C" and data["selection"] == "fixed" and data["loss"] != "none":
            audit[label]["status"] = "incompatible"
            continue
        models[arm][label] = {k: v for k, v in data.items() if k != "prediction"}
    return {"models": models, "audit": audit}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "audit"])
    cli.add_argument("--root", type=Path, default=ROOT / "batch")
    args = cli.parse_args()
    if args.action == "prepare":
        print(prepare(args.root)["sha256"])
    else:
        print(json.dumps(proposals(args.root), indent=2))
