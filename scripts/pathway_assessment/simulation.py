"""Monte Carlo controls on known equations with ambiguous graph requirements."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import control, inference, questions
from .questions import Answer, Decision
from .witness import Pair, p_values

ALPHA = 0.025
SEED = 20261225


def _counts(a: Answer, truth: np.ndarray) -> dict:
    support = a.status == Decision.SUPPORT.value
    challenge = a.status == Decision.CHALLENGE.value
    p = a.conditional
    return {
        "decisions": dict(Counter(a.status)),
        "false_support": int((support & ~truth).sum()),
        "false_challenge": int((challenge & truth).sum()),
        "brier_raw": float(np.mean((p - truth) ** 2)),
        "mean_raw": float(np.mean(p)),
        "mean_lower": float(np.mean(a.lower)),
        "mean_upper": float(np.mean(a.upper)),
        "mean_width": float(np.mean(a.upper - a.lower)),
    }


def _witness(y: np.ndarray, d: control.Design) -> dict:
    """Two prespecified matched comparisons as a separate, model-free control."""
    series = y.reshape(len(y), len(d.channels), 4, control.N)
    sigma = np.ones((4, control.N))  # observations already whitened by SD
    stock = Pair("w", "G", (0, 1), tuple(range(control.N)), True, True)
    wp = p_values(series[:, 1], sigma, stock, delayed=False)
    out = {"stock_input": int((wp < ALPHA / 2).sum())}
    if d.controlled and "D" in d.channels:
        # Under the control design only R is perturbed, not its upstream signal.
        # Times index post-start samples. At the 10th endpoint R has rejoined.
        lag = Pair(
            "R",
            "D",
            (2, 3),
            tuple(range(control.REJOIN - 1, control.N)),
            True,
            True,
            equal_present=True,
            algebraic_endpoint=True,
        )
        dp = p_values(series[:, 2], sigma, lag, delayed=True)
        out["delayed_loss"] = int((dp < ALPHA / 2).sum())
        out["entire"] = int((np.maximum(wp, dp) < ALPHA / 2).sum())
    return out


def _assess(d: control.Design, y: np.ndarray, ids: np.ndarray) -> dict:
    """One confidence set and one likelihood per repetition across all claims."""
    e = inference.compare(d.bank, y, probabilities=np.ones(len(d.bank)), alpha=ALPHA)
    spec = questions.summarize(e, d.labels)
    weaker = questions.summarize(e, {"delayed_stock": d.stock_lag})
    extra = {"entire": spec.entire, **weaker.components}
    answers = spec.components | extra
    metrics = {}
    wrong = np.zeros(len(y), dtype=bool)
    for name, a in answers.items():
        truth = np.array(a.labels)[ids]
        wrong |= ((a.status == Decision.SUPPORT.value) & ~truth) | (
            (a.status == Decision.CHALLENGE.value) & truth
        )
        metrics[name] = _counts(a, truth)
    y_true = np.array(spec.entire.labels)[ids]
    selected = e.survives[np.arange(len(y)), ids]
    if (wrong & selected).any():
        raise AssertionError("A true supported graph contradicts a decisive answer")
    product = np.prod([a.conditional for a in spec.components.values()], axis=0)
    gap = abs(product - spec.entire.conditional)
    return {
        "n": len(ids),
        "summaries": metrics,
        "wrong_decisive_any": int(wrong.sum()),
        "truth_excluded": int((~selected).sum()),
        "joint_vs_product": {
            "product_brier_raw": float(np.mean((product - y_true) ** 2)),
            "mean_absolute_difference": float(gap.mean()),
            "max_absolute_difference": float(gap.max()),
            "difference_over_005": int((gap > 0.05).sum()),
        },
        "matched_support_only": _witness(y, d),
        "first": {
            "graph": e.names[ids[0]],
            "answers": {k: a.readout(0) for k, a in answers.items()},
            "failure_sets": questions.failure_sets(e, spec, 0),
            "survivors": [
                n for n, ok in zip(e.names, e.survives[0], strict=True) if ok
            ],
        },
    }


def _sample_prior(d: control.Design, n: int, rng: np.random.Generator) -> dict:
    ids = rng.integers(len(d.bank), size=n)
    y = rng.standard_normal((n, len(d.bank[0].mu)))
    for i, b in enumerate(d.bank):
        mask = ids == i
        weights = rng.standard_normal((int(mask.sum()), b.loadings.shape[1]))
        y[mask] += b.mu + weights @ b.loadings.T
    return _assess(d, y, ids)


def simulate(
    *, controlled: bool, measured: bool, repetitions: int, prior_draws: int
) -> dict:
    """Separate RNG stream for each experimental design and truth condition."""
    if min(repetitions, prior_draws) < 1:
        raise ValueError("Need at least one repetition")
    d = control.design(controlled=controlled, measured=measured)
    streams = np.random.SeedSequence([SEED, int(controlled), int(measured)]).spawn(
        len(d.bank) + 3
    )
    records = {}
    for i, b in enumerate(d.bank):
        mean = b.mu + b.loadings.sum(axis=1)
        y = mean + np.random.default_rng(streams[i]).standard_normal(
            (repetitions, len(mean))
        )
        records[b.name] = _assess(d, y, np.full(repetitions, i))
    names = [b.name for b in d.bank]
    which = names.index("serial_1")
    serial = d.bank[which]
    weak = serial.mu + 0.03 * serial.loadings.sum(axis=1)
    y = weak + np.random.default_rng(streams[-3]).standard_normal(
        (repetitions, len(weak))
    )
    records["weak"] = _assess(d, y, np.full(repetitions, which))
    outside = serial.mu + serial.loadings.sum(axis=1)
    # All candidate predictions share the same upstream reading. Add a
    # two-SD discrepancy there to check the common lack-of-fit safeguard.
    outside[: 4 * control.N] += 2
    y = outside + np.random.default_rng(streams[-2]).standard_normal(
        (repetitions, len(outside))
    )
    e = inference.compare(d.bank, y, probabilities=np.ones(len(names)), alpha=ALPHA)
    return {
        "channels": list(d.channels),
        "controlled": controlled,
        "identity_gap": d.identity_error,
        "aliases": [[names[i] for i in g] for g in e.aliases if len(g) > 1],
        "common_df": e.common_df,
        "graph_df": dict(zip(names, e.branch_df, strict=True)),
        "fixed": records,
        "prior": _sample_prior(d, prior_draws, np.random.default_rng(streams[-1])),
        "outside": {
            "n": repetitions,
            "empty": int((~e.survives.any(axis=1)).sum()),
            "shared_lack_of_fit": int((e.common_p < ALPHA / 2).sum()),
        },
    }
