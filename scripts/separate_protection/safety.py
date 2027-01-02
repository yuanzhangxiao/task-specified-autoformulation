"""Recheck inherited proofs, named amendments, and observable domain safety."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.discovery_llm import protocol
from scripts.feedback_paths import integrate, issue
from scripts.information_revision import admission, resolution
from scripts.robust_transfer import deploy
from scripts.robust_transfer.surgery import Seed


def probes(t) -> dict:
    """Outcome-free stress cases on the original clock, with observed starts.

    Use a held initial signal, a held final signal, and the reversed command
    for every row. Never fit to these questions or impute a desired answer.
    """
    records = {}
    for row in t.rows:
        s = integrate.inputs(row)
        for index in (0, -1, None):

            def series(v, j=index):
                return [v[j]] * len(v) if j is not None else list(reversed(v))

            q = s | {
                mode: {k: series(v) for k, v in s[mode].items()}
                for mode in ("inputs", "auxiliaries")
            }
            issue.schedule_only(t.brief, [q])
            records[protocol.digest(q)] = q
    return records


def failures(t, point, designs) -> dict:
    """A usable substitute does not count as success of the proposed primary."""
    bad = {}
    for key, q in designs.items():
        _, problems = deploy.attempt(t, "fit", point, q)
        if problems:
            bad[key] = problems
    return bad


def certificates(old: dict, new: dict) -> list[str]:
    reasons = []
    if old.get("verified") and not new.get("verified"):
        reasons.append("lost_proof")
    for role, face in old.get("faces", {}).items():
        if face["verified"] and not new.get("faces", {}).get(role, {}).get("verified"):
            reasons.append("lost_face_" + role)
    key = "bounded_on_finite_horizons_in_domain"
    if old.get("growth", {}).get(key) and not new.get("growth", {}).get(key):
        reasons.append("lost_growth_bound")
    return reasons


def amendments(t, incumbent, point) -> list[dict]:
    """Retest indexed input amendments and approved composite gains.

    Joint rewrites have their own precursor-specific deletion test. Here an
    unstable deletion is inconclusive and cannot approve a replacement.
    """
    seed = Seed.parent(point)
    result = point["result"]
    evidence = admission.contribution(t, seed, result)
    indices = set()
    for record in incumbent.get("ablation", ()):
        if record["term"] == "input":
            block = record.get("indices") or [record["index"]]
            indices.add(tuple(block))
    if incumbent.get("deletion") and incumbent.get("initial"):
        indices.add((incumbent["initial"]["gain_index"],))
    for block in sorted(indices):
        if not block or any(
            type(i) is not int or not 0 <= i < len(seed.model["flows"]) for i in block
        ):
            raise ValueError("Invalid registered amendment")
        theta = np.array(seed.theta)
        gain = float(max(abs(theta[list(block)])))
        theta[list(block)] = 0.0
        erased = resolution.simulate(t, replace(seed, theta=theta.tolist()), 1)
        change = erased["loss"] - result["loss"] if "loss" in erased else None
        evidence.append(
            {
                "term": "input",
                "indices": list(block),
                "issues": erased["issues"],
                "gain": gain,
                "loss_change": change,
                "passed": bool(gain > 1e-10 and change is not None and change > 1e-12),
            }
        )
    return evidence
