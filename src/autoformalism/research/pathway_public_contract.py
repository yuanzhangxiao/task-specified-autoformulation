"""Bind reviewed pathway obligations to the corrected public release."""

import hashlib
import json
from pathlib import Path

from autoformalism.expressions import ValidationContext
from autoformalism.rebuttal.mechanisms import MechanismEvaluationSpec
from autoformalism.research.freeze_contract import load_contract
from autoformalism.research.phase_c_inputs import rename_channels
from autoformalism.staged_topology import build_scientific_brief
from autoformalism.targets import PublicTargetContract

CONFIGS = Path(__file__).resolve().parents[3] / "configs"


def load_pathway_contract(packet: Path, profile: str) -> dict:
    """Read only the public prompt, roles and reviewed target/mechanism declarations."""
    contract = load_contract(packet)
    prompt = (packet / "proposer_prompt.txt").read_text()
    prompt_digest = hashlib.sha256(prompt.encode()).hexdigest()
    expected = (
        contract["benchmark_id"].removesuffix("_rates_v1").removesuffix("_reset_v1")
    )
    if (
        not profile.startswith("phase_b_")
        or profile.replace("phase_b_", "phase_c_", 1) != expected
    ):
        raise ValueError("Reviewed profile does not belong to this public release")
    hashes = {}

    def read(folder):
        raw = (CONFIGS / folder / "specs" / f"{profile}.json").read_bytes()
        record = json.loads(raw)
        if record["benchmark_id"] != profile:
            raise ValueError("Reviewed public profile identifier differs")
        hashes[folder] = hashlib.sha256(raw).hexdigest()
        return rename_channels(record) | {
            "benchmark_id": contract["benchmark_id"],
            "public_prompt_sha256": prompt_digest,
        }

    target = PublicTargetContract.model_validate(read("target_eval/phase_b_v2"))
    mechanism = MechanismEvaluationSpec.model_validate(
        read("mechanism_eval/phase_b_v1")
    )
    context = ValidationContext.model_validate(
        {k: contract[k] for k in ("targets", "external_inputs", "auxiliaries")}
    )
    brief = build_scientific_brief(prompt, context, target, mechanism)
    requirements = [
        {"id": r.id, "text": r.public_requirement} for r in brief.requirements
    ]

    def normalize(words):
        return words.rstrip(".").casefold()

    if {normalize(r["text"]) for r in requirements} != {
        normalize(r["text"]) for r in contract["requirements"]
    }:
        raise ValueError("Reviewed mechanisms differ from the current public prompt")
    paths = [
        {
            "source": src,
            "target": dst,
            "requirement_id": r.id,
            "kind": "delayed_path" if r.requires_dynamic_memory else "path",
        }
        for r in brief.requirements
        for src in r.drivers
        for dst in r.targets
    ]
    for dep in brief.target_dependencies:
        if len(dep.acceptable_sources) != 1:
            raise ValueError(
                "This route generator requires a single reviewed composition source"
            )
        if not all(
            part.casefold() in prompt.casefold()
            for part in dep.public_requirement.split("; ")
        ):
            raise ValueError(
                "Reviewed composition differs from the current public prompt"
            )
        (source,) = dep.acceptable_sources
        key = f"composition_{source}_{dep.target}"
        requirements.append({"id": key, "text": dep.public_requirement})
        paths.append(
            {
                "source": source,
                "target": dep.target,
                "requirement_id": key,
                "kind": "path",
            }
        )
    return contract | {
        "requirements": requirements,
        "required_paths": paths,
        "reviewed_profile": profile,
        "reviewed_hashes": hashes,
    }
