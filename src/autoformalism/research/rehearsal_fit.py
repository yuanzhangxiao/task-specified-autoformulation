"""One training fold, one fresh constructor graph, one bounded recovery.

The caller owns the checkpoint for each (contract, graph, fold, budget). No
history, evaluator labels or subsequent development events enter either solve.
"""

from __future__ import annotations

from autoformalism.research import candidate_fitting as ordinary
from autoformalism.research import candidate_recovery as recovery
from autoformalism.research import common_admission as gates
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash

PROTOCOL = "training-rehearsal-fit-1"
# Upper envelope for two starts, every possible resolution, one rare block
# and one joint solve plus its confirmation. The profiled and ordinary
# pooled searches are mutually exclusive.
MAX_RECOVERY = 2 * (
    max(len(recovery.GRIDS), 2) * sum(recovery.POOLED)
    + recovery.BLOCK
    + recovery.JOINT
    + recovery.CONFIRM
)


def _continue(
    contract: dict, spec: dict, train: list[dict], record: dict, ledger: dict
) -> dict | None:
    """Mirror Orion's recovery intake in memory, retaining both original starts."""
    if record["decision"]["action"] != "continue_fit" or not record["fit"]:
        return None
    support = ordinary.analyze_support(contract, spec, train)
    if (
        record["input_sha256"] != content_hash([contract, spec, train])
        or record["support"] != support
    ):
        raise ValueError("Changed candidate or training fold")
    if len(record["starts"]) != 2:
        return None
    engine = ordinary._Engine(contract, spec, train, support, record["seed"])
    engine.set_resolution(recovery.STEPS)
    proofs = recovery.reductions.inactive(engine)
    for name in proofs:
        engine.free[engine.keys.index(name)] = False
    if not engine.free.any():
        return None

    def step(name, upstream, compute):
        if name in ledger:
            raise ValueError("Duplicate recovery stage")
        trial = compute()
        ledger[name] = {"inputs": content_hash(upstream), "calls": trial["calls"]}
        return trial

    try:
        return recovery.run(engine, record, proofs, step)
    except ValueError as exc:
        # A failed finer-grid start is an unresolved numerical result. Input
        # verification failures and other unexpected errors remain fatal.
        if str(exc) not in {
            "No admissible start on independent backoff path",
            "Saved incumbent no longer passes replay",
        }:
            raise
        return {"failure": str(exc)}


def _audit(contract: dict, spec: dict, train: list[dict], result: dict) -> dict:
    """Recompute fitted edges, both rollout grids, mechanisms and input effects."""
    fitted = result["fit"]
    if not fitted:
        return {}
    if (
        fitted["graph_sha256"] != content_hash(spec["graph"])
        or fitted["formula_sha256"] != content_hash(spec["formula"])
        or fitted["effective_sources"]
        != solver._effective_sources(
            spec["graph"], spec["formula"], fitted["parameters"]
        )
    ):
        raise ValueError("Selected parameters do not match the fitted graph")
    replay = gates.replay(spec, fitted, train, "train", contract)
    if (
        replay["reasons"]
        or replay["curves"] != result["curves"]
        or replay["nmse"] != result["nmse"]
    ):
        raise ValueError("Selected training replay changed")
    audit = gates.assess(contract, spec, fitted, train)
    use = gates.qualify(contract, spec, fitted, train, replay)
    return {
        "features": audit["features"],
        "input_use": use["inputs"],
        "reasons": sorted(set(audit["reasons"] + use["reasons"])),
        "contrasts": ordinary.fit_contrasts.assess(
            contract, train, replay["curves"], fitted["scales"]
        ),
    }


def fit(
    contract: dict,
    spec: dict,
    train: list[dict],
    *,
    seed: int = 100,
    calls_per_start: int = 500,
    recover: bool = True,
) -> dict:
    """Return the replayed checkpoint even on non-retention for diagnostic use.

    Only status='retain' is eligible for downstream checks. The search ledger
    excludes sensitivity probes (separate count), replays and guard audits.
    The recovery ceiling is additional to the ordinary per-start allowance.
    """
    if type(recover) is not bool:
        raise ValueError("Expected a boolean recovery switch")
    contract = {"required_inputs": [], **contract}
    parent = ordinary.fit_candidate(
        contract, spec, train, seed=seed, calls_per_start=calls_per_start
    )
    ledger = {}
    continuation = _continue(contract, spec, train, parent, ledger) if recover else None
    completed = continuation is not None and "failure" not in continuation
    result = continuation if completed else parent
    extra = sum(item["calls"] for item in ledger.values())
    if (
        (completed and extra != continuation["search_calls"])
        or extra > MAX_RECOVERY
        or parent["search_calls"] > 2 * calls_per_start
    ):
        raise ValueError("Unexpected search budget")
    decision = result["decision"]
    audit = _audit(contract, spec, train, result)
    if decision["action"] == "retain" and (
        not result["numerical_agreement"]
        or not audit
        or audit["reasons"]
        or audit["contrasts"]["failures"]
        or audit["contrasts"]["unresolved"]
    ):
        raise ValueError("Unconfirmed retention")
    return {
        "protocol": PROTOCOL,
        "training_only": True,
        "input_sha256": parent["input_sha256"],
        "spec": spec,
        "status": decision["action"],
        "decision": decision,
        "fit": result["fit"],
        "curves": result["curves"],
        "metrics": {
            "nmse": result["nmse"],
            "per_target": result["per_target"],
            "numerical_agreement": result["numerical_agreement"],
            "reasons": decision["reasons"],
            "effective_sources": (result["fit"] or {}).get("effective_sources"),
            "contrasts": audit.get("contrasts"),
        },
        "audit": audit,
        "budget": {
            "ordinary_limit": 2 * calls_per_start,
            "ordinary_calls": parent["search_calls"],
            "recovery_limit": MAX_RECOVERY if recover else 0,
            "recovery_calls": extra,
            "recovery_stages": ledger,
            "search_calls": parent["search_calls"] + extra,
            "sensitivity_calls": sum(
                ((record or {}).get("information") or {}).get("calls", 0)
                for record in (parent, continuation)
            ),
        },
        "ordinary": parent,
        "recovery": continuation,
    }
