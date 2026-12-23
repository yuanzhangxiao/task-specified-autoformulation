"""Keep model credibility, compatibility and scientific exclusions separate."""

from __future__ import annotations

from math import floor, log, pi

import numpy as np
from scipy.special import gammaincc, logsumexp

from scripts.graph_release import bayes
from scripts.ordered_assessment import assessment, bank, exchange

from . import contrasts, models


def permutation(
    menu: models.Menu,
    b: np.ndarray,
    groups: exchange.Matches,
    orders: np.ndarray,
    alpha: float,
) -> dict:
    """Reassign complete events within matched groups under two nested nulls."""
    n = len(orders)
    k = floor(n * alpha)
    if not k or not contrasts.active(menu):
        return {
            "depth": 0,
            "reason": "insufficient_assignments" if not k else "no_active_model",
        }

    def rows(history):
        v = groups.center(b, history=history).reshape(groups.full.shape)
        return v[orders].reshape(n, -1)

    full, lag = rows(False), rows(True)
    common = {"C": np.full(n, -np.inf), "H": np.full(n, -np.inf)}
    memory = np.full(n, -np.inf)
    history = []
    for m, w in contrasts.active(menu):
        law = m.law

        def scores(x, late, law=law):
            centered = groups.center(
                np.column_stack((law.mu, law.loadings)), history=late
            )
            return contrasts.Density.build(centered[:, 0], centered[:, 1:]).score(x)

        common[m.label] = np.logaddexp(common[m.label], w + scores(full, False))
        if m.label == "H":
            memory = np.logaddexp(memory, w + scores(lag, True))
            history.append(w)

    if history:
        memory -= logsumexp(history)
    else:
        memory.fill(0.0)
    action, _, s = exchange.allocate(common["C"], common["H"], memory, k)
    if np.count_nonzero(action) > k or (np.any(action == 2) and not groups.lag.any()):
        raise ArithmeticError("Invalid permutation decision")
    return {
        "depth": int(action[0]),
        "rank": int((s >= s[0]).sum()),
        "history_rank": int((memory >= memory[0]).sum())
        if groups.lag.any() and history
        else None,
        "assignments": n,
        "allocations": int((action > 0).sum()),
    }


def span_check(menu: models.Menu, b: np.ndarray) -> dict:
    """Test a supermodel containing all affine branches on fresh responses.

    QR retains every direction, including any redundant columns' orthogonal
    completion. This enlarges the reference space, never shrinking it via a
    data-dependent numerical rank threshold. A saturated test supplies no p.
    """
    parts = []
    for m in menu:
        law = m.law
        parts.extend([law.mu, law.loadings])
        if law.envelope is not None:
            parts.append(law.envelope)
    x = np.column_stack(parts)
    q = np.linalg.qr(x[:, np.any(x != 0.0, axis=0)], mode="reduced")[0]
    df = len(b) - q.shape[1]
    residual = b - q @ (b @ q)
    rss = float(residual @ residual)
    return {
        "df": df,
        "rss": rss,
        "p": float(gammaincc(df / 2, rss / 2)) if df else None,
    }


def prediction(menu: models.Menu) -> np.ndarray:
    """Pre-assessment mixture mean in displacement SDs."""
    return sum(np.exp(m.logweight) * m.law.mu for m in menu)


def weights(menu: models.Menu, b: np.ndarray, dims: tuple[int, int], cfg: dict):
    """One full B likelihood per model. Do not count the rank test again."""
    if not menu:
        return {"withhold": ["no_model"], "raw": None, "cut": 0}, None, None
    marginal, _ = bayes.model_scores(tuple(m.law for m in menu), b)
    if not np.isfinite(marginal).all():
        raise ArithmeticError("Nonfinite assessment evidence")
    pre = models.masses(menu)
    post = models.masses(menu, marginal)
    nr = len({m.label for m in menu})
    check = span_check(menu, b)
    warning = check["p"] is not None and check["p"] < cfg["family_alpha"]
    flags = assessment.disclosure(nr, dims, warning)
    if not check["df"]:
        flags.append("saturated_span")
    logjoint = marginal + np.array([m.logweight for m in menu])
    report = {
        "fit": np.exp(pre).tolist(),
        "raw": np.exp(post).tolist(),
        "cut": assessment.posterior_action(post, cfg["probability_cut"])
        if nr == 3
        else 0,
        "span": check,
        "withhold": flags,
        "mse_sd2": float(np.mean((prediction(menu) - b) ** 2)),
        "log_predictive_density_sd": float(
            logsumexp(logjoint) - len(b) * log(2 * pi) / 2
        ),
        "posterior_graphs": dict(
            zip(
                (m.law.name for m in menu),
                np.exp(bayes.normalize(logjoint)).tolist(),
                strict=True,
            )
        ),
    }
    return report, pre, post


def hypotheses(depth: int, pre, post, disclose: bool, source: str, target: str):
    """Apply the same surviving set to each reading of the queried requirement."""
    if disclose and (pre is None or post is None):
        raise ValueError("Cannot issue probabilities without a forecast")
    clauses = assessment.clauses(depth, pre, post, disclose)
    labels = {
        "reference": "influence_required",
        "incomplete": "unspecified",
        "incorrect": "influence_forbidden",
        "over_restrictive": "current_only",
        "ambiguous": "current_or_history",
    }
    for clause in clauses.values():
        clause["driver"] = source
        for key in ("required_responses", "required_history"):
            clause[key] = [target if s == "y" else s for s in clause[key]]
    return {
        "source": source,
        "target": target,
        "questions": {labels[k]: v for k, v in clauses.items()},
    }


def answer(decision: dict, report: dict | None = None):
    """Missing, unsupported or contradictory fits cannot themselves remove a class."""
    d = decision["depth"]
    if type(d) is not int or d not in range(len(bank.CLASSES)):
        raise ValueError("Invalid depth")
    reasons = [
        decision.get("reason", ("insufficient_evidence", "influence", "history")[d])
    ]
    prob = None
    if report:
        flags = report["withhold"]
        reasons.extend(flags or ["conditional_probabilities"])
        if not flags:
            prob = report["raw"]
    return {"keep": list(bank.CLASSES[d:]), "prob": prob, "reason": ", ".join(reasons)}
