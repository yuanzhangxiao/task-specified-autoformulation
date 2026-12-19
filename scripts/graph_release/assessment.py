"""Independent predictive assessment of requested pathways on training events.

Freeze a small set of rival equations and gain laws on part A. Audit them
on part B, once. A scientific requirement may be disputed, but this module
never quietly relaxes the admissibility constraints of the deployment fit.
"""

from __future__ import annotations

from itertools import combinations
from math import log, log1p

import numpy as np
from scipy.special import expit, logsumexp

from autoformalism.staged_topology import content_hash

from . import basis, bayes, construct
from .topology import Fact

POLICY = {
    "alpha": 0.025,
    "width": 12,
    "outside": 0.1,
    "prior_width": 3.0,
    "minimum_events": 4,
    "version": "conditional-predictive-1",
}


def split(rows: list[dict]) -> tuple[list, list]:
    """Use only event identifiers, before response-based search or fitting."""
    order = sorted(
        rows, key=lambda r: content_hash([POLICY["version"], r["trajectory_id"]])
    )
    return order[::2], order[1::2]


def _outside(delta: np.ndarray, starts: np.ndarray) -> float:
    """A proper reserve density with no assigned truth value for the mechanism.

    Independent levels, random walks, or innovations around local extrapolation.
    Restart at each event. The transformations are triangular with unit diagonal.
    As for named models, the common standard-normal constant is omitted.
    """
    diff = delta - np.roll(delta, 1)
    diff[starts] = delta[starts]
    second = diff - np.roll(diff, 1)
    second[starts] = diff[starts]
    scores = []
    for x in (delta, diff, second):
        for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
            scores.append(-0.5 * (x @ x) / s**2 - len(x) * log(s))
    return float(logsumexp(scores) - log(len(scores)))


def _claims(c: dict, y: str) -> dict[str, bayes.Claim]:
    required = []
    forbidden = set()
    claims = {}
    for clause in c["required"]:
        terms = frozenset(Fact(*s) for s in clause)
        if any(f.target != y for f in terms):
            continue
        required.append(terms)
        claims["required_" + str(len(required))] = bayes.Claim((terms,))
    groups = {}
    for f in c["excluded"]:
        if f[1] == y:
            groups.setdefault(f[0], set()).add(Fact(*f))
            forbidden.add(Fact(*f))
    for k, v in groups.items():
        claims["forbidden_" + k] = bayes.Claim(forbidden=frozenset(v))
    if claims:
        claims["joint"] = bayes.Claim(tuple(required), frozenset(forbidden))
    return claims


def _fit_design(c: dict, a: list, y: str) -> tuple:
    """The function has no argument containing later evidence events."""
    info = basis.settings(a, c)
    library = basis.vocabulary(c, info, y, expanded=True)
    data = construct.outcome(c, a, y)
    design = basis.features(a, c, info, library, [], construct.POLICY["verify"])
    chosen, _ = construct._nominate(design, data.change, library, POLICY["width"])
    # Keep simple and lagged rivals even if they receive no useful excitation
    # in A. Rare interventions may occur only in B. A one-term challenger is
    # retained for each missing representative beyond the combination limit.
    extra = []
    for i, t in enumerate(library):
        if i not in chosen and t.shape == "linear" and t.rate in (-1, 1):
            extra.append(i)
    menu = tuple(library[i] for i in chosen + extra)
    supports = [
        ix
        for k in range(construct.POLICY["terms"] + 1)
        for ix in combinations(range(len(chosen)), k)
    ]
    supports.extend((i,) for i in range(len(chosen), len(menu)))
    sd = c["independent_gaussian_sd"][y]
    width = POLICY["prior_width"] * max(data.scale, sd)
    return (
        info,
        menu,
        supports,
        design[:, chosen + extra] * width / sd,
        data.change / sd,
        width,
    )


def _interpret(claim, bank, result, outside):
    mask = np.array([claim.holds(b.support) for b in bank], dtype=bool)
    s = result.statement(mask)
    p = min(1.0, float(s["posterior"]))
    interval = [(1 - outside) * p, min(1.0, (1 - outside) * p + outside)]
    if not s["yes_remains"] and not s["no_remains"]:
        status = "inadequate_roster"
    elif not s["both_sides"]:
        status = "no_comparison"
    elif s["yes_remains"] and s["no_remains"]:
        status = "unresolved"
    elif s["yes_remains"]:
        status = "required_within_roster"
    else:
        status = "challenge_within_roster"
    return {
        "any_of": [sorted(g) for g in claim.required],
        "forbidden": sorted(claim.forbidden),
        "disposition": status,
        "true_models": int(mask.sum()),
        "false_models": int((~mask).sum()),
        "prior_given_A": min(1.0, float(s["prior"])),
        "posterior_named": p if s["both_sides"] else None,
        "log_bayes_factor": None
        if not s["both_sides"]
        else float(s["log_bayes_factor"]),
        "unknown_outside_label": interval if s["both_sides"] else None,
    }


def _one(c, a, b, y, alpha):
    """Use a joint mixture for all statements about one output."""
    claims = _claims(c, y)
    info, menu, supports, first, obs_a, width = _fit_design(c, a, y)
    sd = c["independent_gaussian_sd"][y]
    matrix = (
        basis.features(b, c, info, menu, [], construct.POLICY["verify"]) * width / sd
    )
    bank = []
    costs = []
    for i, ix in enumerate(supports):
        terms = [menu[j] for j in ix]
        graph = basis.base(y)
        resources = set()
        cost = 0
        for t in terms:
            edit = t.edit(y)
            graph |= edit.graph
            resources.update(edit.resources)
            cost += edit.cost
        label = graph.support(frozenset({y}))
        prefix = bayes.Branch(str(i), label, np.zeros(len(obs_a)), first[:, ix])
        future = bayes.Branch(str(i), label, np.zeros(len(matrix)), matrix[:, ix])
        predicted, _ = prefix.posterior_predictive(obs_a, future)
        bank.append(predicted)
        costs.append(cost + len(resources))
    # Predictive prior on supports fixed *conditional* on A, not a posterior
    # computed by reusing A to score a menu selected with A. Halve weight
    # per added gain and normalize costs conditionally on support size.
    log_prior = -log(2.0) * np.array(costs)
    sizes = np.array([len(s) for s in supports])
    for k in set(sizes):
        loc = sizes == k
        log_prior[loc] -= logsumexp(log_prior[loc]) + k * log(2.0)
    log_prior = bayes.normalize(log_prior)
    target = construct.outcome(c, b, y)
    obs_b = target.change / sd
    scores, caps = bayes.model_scores(tuple(bank), obs_b)
    outside = _outside(obs_b, target.starts)
    weight = POLICY["outside"]
    update = bayes.assess(
        log_prior,
        scores,
        caps,
        alpha=alpha,
        outside=np.asarray(outside),
        reserve=weight,
    )
    outside_post = float(
        expit(log(weight) - log1p(-weight) + outside - logsumexp(log_prior + scores))
    )
    statements = {
        name: _interpret(claim, bank, update, outside_post)
        for name, claim in claims.items()
    }
    top = np.argsort(-update.log_mass, kind="stable")[:3]
    return {
        "statements": statements,
        "alpha": alpha,
        "support_count": len(bank),
        "excluded": int(update.removed.sum()),
        "prior_gain_sd": width,
        "observed_sd": sd,
        "settings_A": info,
        "prior_outside": weight,
        "posterior_outside": outside_post,
        "menu": [t.key() for t in menu],
        "best_named": [
            {
                "terms": [menu[j].key() for j in supports[i]],
                "posterior_named": float(np.exp(update.log_mass[i])),
                "excluded": bool(update.removed[i]),
            }
            for i in top
        ],
    }


def diagnose(c: dict, rows: list[dict]) -> dict:
    """Assess unforced alternatives regardless of the deployable decision.

    Currently integrated for outputs whose drivers are exogenous or measured
    starts only. A coupled coefficient posterior generally is not Gaussian.
    """
    if not c["independent_gaussian_sd"]:
        return {"status": "no_specified_noise_law"}
    if len(rows) < POLICY["minimum_events"]:
        return {"status": "too_few_events_for_split"}
    a, b = split(rows)
    missing = {y: "coupled_gain_law" for y in c["targets"] if c["parents"][y]}
    independent = [y for y in c["targets"] if y not in missing]
    if not independent:
        return {"status": "no_eligible_equations", "deferred": missing}
    alpha = POLICY["alpha"] / len(independent)
    outputs = {y: _one(c, a, b, y, alpha) for y in independent}
    return {
        "status": "conditional_on_roster_and_noise",
        "policy": POLICY,
        "proposal_ids": [r["trajectory_id"] for r in a],
        "assessment_ids": [r["trajectory_id"] for r in b],
        "targets": outputs,
        "deferred": missing,
        "meaning": "possible paths with shared gains, before enforcing the prompt",
        "deployment": "never override requested requirements",
    }
