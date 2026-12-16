"""Build the training-only input to the fitting rehearsal from public releases."""

from __future__ import annotations

from autoformalism.research import common_construction, prose_reader
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as public

TASKS = {
    "t2-easy": public.TASKS["t2-easy"],
    "t2-hard": "phase_c_dalla_man_t2_canonical_named_hard_rates_v1",
    "cstr-easy": public.TASKS["cstr-easy"],
    "cstr-hard": public.TASKS["cstr-hard"],
    "basin": public.TASKS["basin"],
}


def prepare(task: str, limit: int = 1) -> dict:
    """Use the shared reader and preserve the constructor's exact shortlist order.

    Task labels locate the two input files only. The caller checkpoints this
    packet before fitting and owns subsequent numerical or revision decisions.
    """
    if task not in TASKS:
        raise ValueError("Unknown fitting task")
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive candidate limit")
    release = TASKS[task]
    packet = public.PUBLIC / release
    prompt = (packet / "proposer_prompt.txt").read_text()
    train = public.events(packet, "train")
    choice = prose_reader.incumbent(prompt, train)
    if choice is None:
        raise ValueError("No supported interpretation of this public task")
    reader, contract = choice
    pool = common_construction.generate(contract, train, limit)
    specs = [entry["spec"] for entry in pool["shortlist"]]
    return {
        "contract": contract,
        "train": train,
        "candidates": specs,
        "metadata": {
            "release": release,
            "reader": reader,
            "limit": limit,
            "prompt_sha256": content_hash(prompt),
            "training_sha256": content_hash(train),
            "contract_sha256": content_hash(contract),
            "candidate_sha256": [content_hash(spec) for spec in specs],
        },
    }
