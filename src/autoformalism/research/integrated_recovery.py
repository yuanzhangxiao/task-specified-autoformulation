"""One bounded finer-grid continuation for an unresolved training candidate."""

from __future__ import annotations

from types import SimpleNamespace

from autoformalism.research import adaptive_fitting, fit_progress, fit_protection
from autoformalism.research import candidate_fitting as fitting
from autoformalism.staged_topology import content_hash

PROTOCOL = "integrated-recovery-1"
_PENDING = {"continue_fit", "check_numerics"}


def _starts(original: dict) -> tuple[int, list[dict]]:
    """Continue each pooled lineage separately, retaining cold starts as fallback."""
    starts = original["starts"]
    warm = starts.copy()
    steps = 0
    for attempt in original["attempts"]:
        if attempt["stage"] != "pooled":
            continue
        if attempt["steps"] not in (2, 4, 8):
            raise ValueError("Expected an original pooled grid")
        steps = max(steps, attempt["steps"])
        if attempt["parameters"] is not None:
            warm[attempt["start"]] = attempt["parameters"]
    if not steps or len(starts) not in (1, 2):
        raise ValueError("Missing original pooled starts")
    # Two identical restarts cannot independently confirm a solution.
    if len(starts) == 2 and warm[0] == warm[1]:
        warm = starts.copy()
    return 2 * steps, warm


def _selected(record: dict) -> dict:
    """Locate the actual reported checkpoint, skipping failed coarse replays."""
    (report,) = [
        a["report"]
        for a in record["attempts"]
        if "report" in a and all(a[k] == v for k, v in record["selected"].items())
    ]
    if report["fit"] != record["fit"]:
        raise ValueError("Changed selected fit")
    return report


def _preserve(
    contract: dict, spec: dict, train: list[dict], original: dict, trial: dict
) -> list[str]:
    """Recheck the old vector at the new resolution without losing prior safeguards."""
    if original["fit"] is None:
        return []
    old, new = original["fit"], trial["fit"]
    if old["scales"] != new["scales"] or old["rk4_substeps"] > new["rk4_substeps"]:
        raise ValueError("Incompatible continuation comparison")
    matched = old | {"rk4_substeps": new["rk4_substeps"]}
    replay = fitting.gates.replay(spec, matched, train, "train", contract)
    if replay["reasons"]:
        return ["incumbent_replay_failed", *replay["reasons"]]
    context = SimpleNamespace(
        contract=contract, spec=spec, train=train, scales=matched["scales"]
    )
    reference = fitting._describe(context, matched, replay)
    after = _selected(trial)
    lost = fit_protection.violations(reference, after)
    lost.extend(fit_protection.lost_responses(_selected(original), after))
    return sorted(set(lost))


def retry(
    contract: dict,
    spec: dict,
    train: list[dict],
    original: dict,
    *,
    calls_per_start: int | None = None,
) -> dict:
    """Spend one additional allowance only on a pending common fit.

    The caller seals this receipt alongside the original. Search and local
    sensitivity counts cover only the retry and exclude independent replays.
    A recovered fit retains its own decision, which may still require review.
    """
    contract = {"required_inputs": [], **contract}
    if original["protocol"] != fitting.PROTOCOL or original[
        "input_sha256"
    ] != content_hash([contract, spec, train]):
        raise ValueError("Different training fold, graph or fitting protocol")
    budget = original.get("progress_budget")
    if calls_per_start is None:
        calls_per_start = (budget or {}).get("reserve") or original["calls_per_start"]
    if type(calls_per_start) is not int or calls_per_start < 6:
        raise ValueError("Expected at least six retry calls per start")
    receipt = {
        "protocol": PROTOCOL,
        "parent_sha256": content_hash(original),
        "calls_per_start": calls_per_start,
        "status": "skipped",
        "reason": "not_pending",
        "result": None,
        "search_calls": 0,
        "information_calls": 0,
    }
    if "continued_from" in original:
        return receipt | {"reason": "already_retried"}
    if original["decision"]["action"] not in _PENDING:
        return receipt
    steps, warm = _starts(original)
    if budget:
        if (
            budget["policy"] != fit_progress.POLICY
            or calls_per_start != budget["reserve"]
        ):
            raise ValueError("Different registered retry reserve")
        left = adaptive_fitting.remaining(
            original["attempts"], original["calls_per_start"], len(warm)
        )
        calls_per_start = min(calls_per_start, min(left))
        receipt.update(calls_per_start=calls_per_start, remaining_before_retry=left)
        if calls_per_start < 6:
            return receipt | {"reason": "insufficient_remaining_budget"}
        warm, receipt["restarted"] = fit_progress.retry_starts(
            original, spec["formula"]["parameters"], warm
        )
    trial = fitting._fit_candidate(
        contract,
        spec,
        train,
        seed=original["seed"],
        calls_per_start=calls_per_start,
        diagnose_structure=True,
        grids=(steps,),
        warm=warm,
        guarded=original.get("guarded", False),
        **({"progress_reserve": 0} if budget else {}),
    )
    trial["continued_from"] = receipt["parent_sha256"]
    receipt.update(
        pooled_steps=steps,
        search_calls=trial["search_calls"],
        information_calls=(trial["information"] or {}).get("calls", 0),
    )
    reason = "numerically_unresolved"
    if trial["numerical_agreement"] and trial["decision"]["action"] not in _PENDING:
        lost = _preserve(contract, spec, train, original, trial)
        if not lost:
            return receipt | {
                "status": "recovered",
                "reason": "terminal_agreement_and_safeguards",
                "result": trial,
            }
        receipt["violations"] = lost
        reason = "incumbent_protection_failed"
    return receipt | {
        "status": "declined",
        "reason": reason,
        "declined_result": trial,
    }
