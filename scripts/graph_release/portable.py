"""Run a graph search from a small public contract on arbitrary channel names."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import assessment, basis, construct, language, locks

POLICY = construct.POLICY


def implementation() -> dict:
    return {
        "code": locks.revision(
            "portable",
            "language",
            "construct",
            "basis",
            "search",
            "contrasts",
            "topology",
            "evidence",
            "assessment",
            "bayes",
        ),
        "policy": POLICY,
        "assessment": assessment.POLICY,
        "intake": content_hash(Path(orion_training.__file__).read_text()),
    }


def _render(term: basis.Term, info: dict) -> str:
    """Plain mathematical notation, for reading only."""
    if term.shape == "one":
        return "1"

    def normalized(s, start=False):
        return f"({s}{'(0)' if start else ''}/{info['scale'][s]:.12g})"

    u = term.sources[0]
    current = normalized(u)
    if term.shape == "product":
        return current + "*" + normalized(term.sources[1])
    return {
        "linear": current,
        "difference": f"({current}-{normalized(u, True)})",
        "square": current + "^2",
        "saturation": f"{current}/(1+abs({current}))",
        "sine": f"sin(pi*{current})",
        "tanh": f"tanh(2*{current})",
        "start": normalized(u, True),
    }[term.shape]


def equations(model: dict) -> list[str]:
    """Display shared-mode ODEs and measured-start algebraic readouts."""
    info = model["settings"]
    result = []
    for eq in model["equations"]:
        y = eq["output"]
        groups = {}
        readout = [y + "(0)"]
        for key, weight in zip(eq["terms"], eq["gains"], strict=True):
            t = basis.Term.parse(key)
            text = _render(t, info)
            g = f"({weight:.12g})"
            if t.rate == -1:
                readout.append(f"{g}*({text} - [{text}]_0)")
            else:
                groups.setdefault(t.rate, []).append(f"{g}*{text}")
        for rate, items in sorted(groups.items()):
            z = basis.state(y, rate)
            drive = " + ".join(items)
            rhs = f"{rate}*({drive} - {z})" if rate else "(" + drive + ")"
            result.extend([f"{z}(0) = 0", f"d({z})/dt = {rhs}/{info['duration']:.12g}"])
            readout.append(z)
        result.append(y + " = " + " + ".join(readout))
    return result


def _evaluate(model: dict, events: list[dict], stride: int) -> list[dict]:
    c = model["contract"]
    return [
        basis.solve(basis.grid(e, c, stride), model["equations"], model["settings"], c)
        for e in events
    ]


def _review(model: dict, train: list[dict]) -> dict:
    """Verify graph, finite-domain behavior and a tighter numerical integration."""
    c = model["contract"]
    eqs = model["equations"]
    facts = construct.full_graph(eqs).support(frozenset(c["targets"]))
    events = [inputs(r) for r in train]
    coarse = _evaluate(model, events, POLICY["stride"])
    fine = _evaluate(model, events, POLICY["verify"])
    metrics = {}
    for y in c["targets"]:
        data = construct.outcome(c, train, y)

        def col(rows, output=y):
            return np.concatenate([r[output][1:] for r in rows])

        replay = col(fine)
        residual = (data.initial + data.change) - replay
        disagreement = (replay - col(coarse)) / data.scale
        rms = float(np.sqrt((disagreement**2).mean()))
        mean, worst = data.scores(residual)
        adequate = bool(
            rms <= POLICY["agreement"]
            and residual @ residual <= data.limit
            and (data.worst is None or worst <= data.worst)
            and (data.bound is None or np.max(np.abs(residual)) <= data.bound)
        )
        metrics[y] = {
            "mean_nmse": mean,
            "worst_nmse": worst,
            "normalized_mesh_difference": rms,
            "adequate": adequate,
        }
    return {
        "admissible": all(v["adequate"] for v in metrics.values()),
        "facts": sorted(facts),
        "verification": metrics,
    }


def _search(c, train):
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return construct.construct(c, train)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {
            "models": [],
            "reason": f"unresolved numerical design ({type(exc).__name__})",
        }
    except ValueError as exc:
        if str(exc) != "Model leaves a declared output domain":
            raise
        return {"models": [], "reason": "upstream prediction leaves declared domain"}


def select(search: dict, train: list[dict]) -> dict:
    """A numerical failure never counts as a logical impossibility."""
    models = []
    diagnostics = []
    for eqs in search["models"]:
        model = {
            "settings": search["settings"],
            "contract": search["contract"],
            "equations": eqs,
        }
        try:
            review = _review(model, train)
        except (ArithmeticError, ValueError) as exc:
            diagnostics.append({"admissible": False, "reason": str(exc)})
            continue
        diagnostics.append(review)
        if review["admissible"]:
            models.append(model | {"display": equations(model), "graph_review": review})
    passes = search.get("passes", {})
    unresolved = any(
        p["status"] == "incomplete" for tries in passes.values() for p in tries
    )
    revisions = [y for y, attempts in passes.items() if len(attempts) > 1]
    out = {
        "work": {
            "fits": sum(t["work"]["fits"] for steps in passes.values() for t in steps),
            "expanded": sum(
                t["work"]["expanded"] for steps in passes.values() for t in steps
            ),
            "revised": revisions,
            "incomplete": unresolved,
        },
        "model": None,
        "alternatives": [],
        "reviews": diagnostics,
    }
    if not models:
        reason = (
            "finer resolution or domain check failed"
            if diagnostics
            else search["reason"]
        )
        if unresolved:
            reason = "search budget exhausted without a verified model"
        return out | {"route": "abstain", "reason": reason}
    warnings = []
    if unresolved:
        warnings.append("incomplete search")
    if len(models) > 1:
        warnings.append("multiple adequate supports at the same cost")
    return out | {
        "model": models[0],
        "alternatives": models[1:],
        "route": "warning" if warnings else "original",
        "reason": ", ".join(warnings) or "passed training and replay criteria",
    }


def _assess(c, train):
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return assessment.diagnose(c, train)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {
            "status": "unresolved_numerical_assessment",
            "reason": type(exc).__name__,
        }


def fit(root: Path, prompt: str, rows: list[dict]) -> dict:
    """Issue primary and alternative model graphs, or an auditable abstention."""
    train = orion_training.public_rows(prompt, rows)
    with _lock(root):
        code = implementation()
        identity = content_hash([prompt, train])
        digest = locks.pin(root, {"public": identity}, code)
        report = {
            "engine": "portable",
            "semantics": content_hash(code),
            "plan": digest,
            "public": identity,
            "observation_scope": "training only",
        }
        try:
            c = language.interpret(prompt, train)
        except language.Unsupported as exc:
            return sealed_write(
                root / "export.json",
                report
                | {
                    "route": "abstain",
                    "reason": str(exc),
                    "stage": "interpretation",
                    "model": None,
                    "alternatives": [],
                    "work": {"fits": 0},
                },
            )
        independent = locks.stage(root, "assessment", digest, lambda: _assess(c, train))
        candidates = locks.stage(root, "search", digest, lambda: _search(c, train))
        decision = locks.stage(
            root,
            "decision",
            content_hash([digest, candidates]),
            lambda: select(candidates, train),
        )
        if implementation() != code or content_hash([prompt, train]) != identity:
            raise ValueError("Changed portable inputs or implementation")
        return sealed_write(
            root / "export.json",
            report
            | decision
            | {
                "stage": "graph_and_replay",
                "assessment": independent,
                "search_receipt": content_hash(candidates),
                "evidence": candidates.get("evidence", {}),
            },
        )


def predict(export: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    if (
        export.get("engine") != "portable"
        or export.get("semantics") != content_hash(implementation())
        or export.get("route") not in ("original", "warning")
        or type(alternative) is not int
        or not 0 <= alternative <= len(export["alternatives"])
        or content_hash({k: v for k, v in export.items() if k != "artifact_sha256"})
        != export.get("artifact_sha256")
    ):
        raise ValueError("Expected issued portable export and hypothesis")
    model = [export["model"], *export["alternatives"]][alternative]
    if not model["graph_review"]["admissible"]:
        raise ValueError("Missing graph review")
    return _evaluate(model, events, POLICY["verify"])
