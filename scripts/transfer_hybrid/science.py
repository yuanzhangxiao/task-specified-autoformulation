"""Evaluation-only diagnostics for hypotheses, distinctness and latent recovery."""

from __future__ import annotations

import numpy as np

from . import draws, fit
from . import operators as op

MODES = ("lag", "cascade", "adapt", "ring")


def routes(result):
    ref = fit.as_hypothesis(result["pick"])
    sponsorship = [c["sponsor"] for c in result["fits"] if c["sponsor"]]
    matched = [c for entry in result["predictions"] for c in entry["claims"]]
    forms = [o for o in result["operators"] if o["status"] == "usable"]
    return {
        "invited": len(sponsorship),
        "survived": sum(bool(c) for c in ref.origins),
        "active_nominations": len({c["id"] for c in matched}),
        "checked_terms": sum(c["specified"] > 0 for c in matched),
        "consistent_terms": sum(c["specified"] > 0 and c["match"] for c in matched),
        "hypotheses": [list(t) for t in fit.structural(ref.terms)],
        "extra_offered": len(forms),
        "extra_invited": sum(
            s["initial"]["op"] not in op.NATIVE for s in result["fits"]
        ),
        "extra_retained": sum(t["extended"] for t in result["predictions"]),
        "extra_distinct": sum(t["native_match"] is None for t in result["predictions"]),
    }


def response(label, x):
    """Use the independent generator at the known controlled-draw parameters."""
    op_name = label["law"]

    def flow(u):
        return draws._flow(u, label["rate"], label["mode"])

    if label["post"]:
        h = draws._nonlinear(flow(x), op_name)
    else:
        h = flow(draws._nonlinear(x, op_name))
    return label["coefficient"] * h


def predicted_facts(label, unit, n):
    x = np.ones((2, n)) * unit
    x[1] *= 2
    y = response(label, x)
    pair = y[np.arange(2), np.argmax(np.abs(y), axis=1)]
    ratio = abs(float(pair[1] / pair[0]))
    return {
        "sign": "positive" if pair[0] > 0 else "negative",
        "doubling": "less" if ratio < 1.8 else "more" if ratio > 2.2 else "twice",
        "ratio": ratio,
    }


def shape(label, unit):
    v = draws._nonlinear(op.PROBES * unit, label["law"])
    z = v - draws._nonlinear(np.array([0.0]), label["law"])[0]
    return z / np.linalg.norm(z)


def exact_role(s, role):
    return (s["driver"], s["mode"]) == role


def prediction(label, states, scale, n):
    """Count correct driver, mode and both step predictions as distinct outcomes."""
    driver = label["driver"]
    role = (f"x{driver + 1}", MODES[label["mode"]])
    facts = predicted_facts(label, scale[driver], n)
    matches = [s for s in states if exact_role(s, role)]
    answer = matches[0] if matches else {}
    both = all(answer.get(k) == facts[k] for k in ("sign", "doubling"))
    return {
        "nominated_driver": any(s["driver"] == role[0] for s in states),
        "nominated_role": bool(matches),
        "specified_both": bool(matches)
        and all(answer[k] != "open" for k in ("sign", "doubling")),
        "correct_both": both,
        "expected": facts,
        "role": list(role),
    }


def controlled(label, result, states, n):
    """Compare paths and laws. Do not infer physical recovery from low error."""
    if label["group"] not in ("included", "outside"):
        return None
    scale = result["scale"]
    target = prediction(label, states, scale, n)
    role = tuple(target["role"])
    witness = shape(label, scale[label["driver"]])
    extra = [
        q["text"]
        for q in result["operators"]
        if q["status"] == "usable" and exact_role(states[int(q["route"][1:]) - 1], role)
    ]
    extended = [item for item in extra if op.matches(witness, item)]
    reachable = any(op.matches(witness, c) for c in op.NATIVE)
    terms = fit.as_hypothesis(result["pick"]).terms
    active = [v for v in terms if v.role == role]

    def agreement(v):
        y = op.normalized(v.op, v.scale)
        return min(
            float(np.linalg.norm(witness - y)), float(np.linalg.norm(witness + y))
        )

    placement = [
        v for v in active if v.after == label["post"] or label["law"] == "linear"
    ]
    error = min(map(agreement, placement), default=None)
    estimated = [(t.driver, t.mode) for t in terms]
    true = [role, (f"x{label['other'] + 1}", "lag")]
    drivers = {u for u, _ in result["graph"]["edges"] if u.startswith("x")}
    return target | {
        "in_menu": reachable,
        "specific_suggestion": bool(extended),
        "covered": bool(extended) or reachable,
        "chosen_driver": any(t.driver == role[0] for t in terms),
        "chosen_role": bool(active),
        "chosen_placement": bool(placement),
        "true_single_map": error is not None and error <= 1.0e-7,
        "map_error": error,
        "both_roles": all(r in estimated for r in true),
        "exact_roles": sorted(estimated) == sorted(true),
        "inactive_input_used": bool(drivers - {t[0] for t in true}),
    }


def new_forms(records):
    """Count empirically distinct function classes separately from uses on routes."""
    known = []
    for text in sorted(
        {
            q["text"]
            for trial in records
            for q in trial["operators"]
            if q["status"] == "usable"
        }
    ):
        if not any(op.equivalent(text, g) and op.equivalent(g, text) for g in known):
            known.append(text)
    return known
