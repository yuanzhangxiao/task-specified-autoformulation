"""Reconcile proposed removal laws and bind them in the original coupled graph."""

from __future__ import annotations

from dataclasses import replace

import casadi as ca

from autoformalism.staged_topology import content_hash
from scripts.latent_hybrid import graph
from scripts.latent_predictions import dynamics as dyn
from scripts.shape_screen.flow import Law

from . import balance, binding, certificate, loss_requests
from . import rational as ar


def formula_key(f: balance.Law) -> str:
    def values(m):
        return [[str(x) for x in p] for p in (m.num, m.den)]

    return content_hash([values(m) for m in (f.drive, f.loss, f.readout)])


def check(claim: dict, answer: dict, library: dict) -> dict:
    """Keep every answer in the denominator and fit only proved matches."""
    if answer["status"] != "proposed":
        return {"status": answer["status"]}
    spec = {k: answer["row"][k] for k in loss_requests.FIELDS}
    try:
        law = balance.parse(spec)
    except ValueError as exc:
        return {"status": "not_admissible", "reason": str(exc)}
    offer = balance.assess(claim, law)
    if offer["status"] == "certified":
        tag = "balance_" + formula_key(law)[:20]
        if balance.parse(library.setdefault(tag, spec)) != law:
            raise ArithmeticError("Formula collision")
        control = balance.parse(balance.witness(claim))
        offer.update(id=tag, control_shape=law.shape() == control.shape())
    return offer


def analyze(db: dict, records: list, answers: dict | None) -> dict:
    """A control-only rehearsal consumes no Qwen replies."""
    offers = []
    library = {}
    arms = ("control",) + (loss_requests.ARMS if answers is not None else ())
    roles = {k: {a: set() for a in arms} for k in set(db["mapping"].values())}
    if answers is not None and answers.keys() != {
        key for r in records for key in r["calls"].values()
    }:
        raise ValueError("Incorrect offer roster")
    for rec in records:
        row = db["slots"][rec["slot"]]
        claim = row["claim"]
        test = {"control": {"status": "proposed", "row": balance.witness(claim)}}
        if answers is not None:
            test.update({a: answers[rec["calls"][a]] for a in loss_requests.ARMS})
        considered = {a: check(claim, p, library) for a, p in test.items()}
        if not considered["control"].get("id"):
            raise AssertionError("Missing constructive witness")
        offers.append(rec | {"checks": considered})
        for arm, item in considered.items():
            if name := item.get("id"):
                roles[row["role"]][arm].add(name)
    return {
        "library": library,
        "offers": offers,
        "roles": {k: {a: sorted(v) for a, v in t.items()} for k, t in roles.items()},
    }


def construct(
    law: Law, item: dict, events: list, cal: dyn.Scale, f: balance.Law
) -> Law:
    """Reuse the verified hidden coordinate, units, initialization and readout."""
    linear = certificate.Family(1, f.drive, f.readout, ar.parse("0"), ar.parse("1"))
    base = binding.construct(law, item, events, cal, linear)
    idx = law.targets.index(item["driver"])
    j = law.levels.index(item["hidden"])
    state, u, theta, ports = [
        ca.SX.sym(s, base.core.size1_in(i)) for i, s in enumerate("xupe")
    ]
    rates, out, levels = base.core(state, u, theta, ports)
    if ca.depends_on(out[idx], state[j]):
        raise ValueError("Circular response driver")
    x = (out[idx] - cal.center) / cal.amplitude
    inv = graph.clock(law, events) * ca.exp(-theta[-1]) / item["time_constant"]
    rates[j] = inv * (
        ca.exp(theta[-2]) * binding._signed(f.drive, x)
        - binding._signed(f.loss, state[j])
    )
    core = ca.Function(
        "balance_response", [state, u, theta, ports], [rates, out, levels]
    )
    return replace(base, core=core)
