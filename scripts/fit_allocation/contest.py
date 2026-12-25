"""Run the registered strategies on one training task without forecast commands."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import fit, modes, train
from scripts.transfer_hybrid import records as r

from . import consequences, lattice, market, planning, profiles
from .calibrate import ARMS

ANCHOR = "D"
METHODS = ("s00", "s18", "fixed", "learned", "guarded", "local", "race")
SWEEP = tuple(f"s{k:02d}" for k in range(market.BUDGET))
ALL = tuple(dict.fromkeys(METHODS + SWEEP))


def key(arm: str, seed: int, method: str) -> str:
    """D is shared between seeds and has no language-model input."""
    if method == ANCHOR:
        return ANCHOR
    return f"{arm}{seed}_{method}"


def names(methods):
    return [ANCHOR] + [key(v, s, m) for v in ARMS for s in r.SEEDS for m in methods]


def policies(plans: dict):
    return {
        "learned": plans["learned"]["policy"],
        "fixed": plans["fixed"]["policy"],
        "guarded": plans["guarded"]["policy"],
        "local": {"local": True},
        "race": {"race": True},
        **{v: {"split": k} for k, v in enumerate(SWEEP)},
    }


def structure(h: fit.Hypothesis):
    return tuple(sorted(t.choice for t in h.terms))


def winner(state: market.Market, engine: fit.Engine, cache: dict):
    """Preserve the reference simplicity preference and re-estimate all gains."""
    shortlist = tuple(fit.best_list(state.options))
    if shortlist not in cache:
        pick, gains, loss = engine._refit(shortlist, state.options[0])
        cache[shortlist] = {
            "pick": pick.record(),
            "refit": list(gains),
            "training": loss,
            "refit_fallback": pick not in shortlist,
        }
    return cache[shortlist]


def ticket(s: market.Market) -> dict:
    """Ticket numbers refer to positions in the two sealed reference logs."""
    return {
        "order": [(1 if w.side == market.D else -1) * w.slot for w in s.log],
        "charges": [w.paid.calls for w in s.log],
        "policy": s.trace,
    }


def counts(s: market.Market) -> dict:
    return {
        "slots": len(s.log),
        "trials": s.calls,
        "invalid": sum(x.paid.invalid for x in s.log),
        "guided": sum(x.side for x in s.log),
        "sponsored": sum(bool(x.offer.sponsor) for x in s.log),
        "extended": sum(not modes.ordinary(x.offer.key[1]) for x in s.log),
    }


def opened(backend):
    """Count exactly the menus that this policy accessed, even if cached."""
    # Every ask may expose a menu that the policy never buys.
    return {
        "menus": len(backend.menus),
        "screened": backend.count,
    }


class Meter:
    """Per-policy access log over the shared numerical experiment cache."""

    def __init__(self, backend):
        self.backend = backend
        self.null = backend.null
        self.menus = set()
        self.count = 0

    def quote(self, side, base):
        q = self.backend.quote(side, base)
        if (side, base) not in self.menus:
            self.menus.add((side, base))
            self.count += self.backend.engine.screening.base.attempted
            self.count += self.backend._extra[side].attempted
        return q

    def buy(self, key, cap=None):
        return self.backend.buy(key, cap)


@dataclass
class Runner:
    engine: fit.Engine
    live: profiles.Live
    results: dict
    audits: dict
    d: fit.Hypothesis
    core: fit.Hypothesis
    refits: dict

    def run(self, rule, *, limit=None, audit=False, keep=False):
        meter = Meter(self.live)
        s = market.execute(meter, rule, limit=limit)
        model = winner(s, self.engine, self.refits)
        if not s.best <= self.live.null.selection:
            raise ValueError("Lost the constant alternative")
        if not model["refit_fallback"] and model["pick"][
            "selection"
        ] > s.best + fit.tolerance(s.best):
            raise ValueError("Unregistered selection")
        model_id = ids.content_hash(model)
        self.results[model_id] = model
        h = self.live.proposal.states
        checks = None
        if audit:
            checks = ids.content_hash([model_id, h])
            if checks not in self.audits:
                n = self.engine.training.x.shape[1]
                self.audits[checks] = consequences.audit(model, h, n)
        row = (
            counts(s)
            | opened(meter)
            | {
                "model": model_id,
                "minimum": s.best,
                "has_d": any(v.terms == self.d.terms for v in s.options),
                "has_structure": any(
                    structure(v) == structure(self.d) for v in s.options
                ),
                "has_core": any(v.terms == self.core.terms for v in s.options),
            }
        )
        if keep:
            row["ledger"] = ticket(s)
        if checks:
            row["check"] = checks
        return s, row


def verify_anchor(s, row, expected, model):
    if (
        row["trials"] != expected["arms_cost"]["calls"]
        or any(model[k] != expected[k] for k in model)
        or len(s.log) != len(expected["fits"])
    ):
        raise ValueError("Anchor or original refit changed")
    for v, w in zip(s.log, expected["fits"], strict=True):
        if (
            v.offer.key[1].record() != w["initial"]
            or v.paid.calls != w["calls"]
            or v.offer.sponsor != w["sponsor"]
            or (v.hypothesis.record() if v.hypothesis else None) != w["candidate"]
        ):
            raise ValueError("Different individual fit")


def compare(data: r.Training, proposals: dict, reference: dict, plans: dict) -> dict:
    """Run online policies, then audit against past-search prefixes and match trials."""
    if tuple(proposals) != train.POLICIES or proposals["D"] != fit.EMPTY:
        raise ValueError("Different policies")
    engine = fit.Engine(data)
    models, checks, refits = {}, {}, {}
    full, short, internal = {}, {}, {}
    baseline = profiles.Live(engine, fit.EMPTY)
    core = winner(_core(baseline), engine, refits)
    d = fit.as_hypothesis(reference["D"]["pick"])
    common = fit.as_hypothesis(core["pick"])
    ordinary = Runner(engine, baseline, models, checks, d, common, refits)
    all_d = {"split": market.BUDGET}
    first, full["D"] = ordinary.run(all_d, audit=True, keep=True)
    verify_anchor(first, full["D"], reference["D"], models[full["D"]["model"]])
    matched = {"D": (ordinary, all_d)}
    for arm in ARMS:
        rules = policies(plans[arm])
        for seed in r.SEEDS:
            label = train.name(arm, seed)
            guide = proposals[label]
            if guide.states != proposals[train.name("L", seed)].states:
                raise ValueError("Different hypotheses")
            live = profiles.Live(engine, guide)
            worker = Runner(engine, live, models, checks, d, common, refits)
            sessions = {}
            for method, rule in rules.items():
                name = key(arm, seed, method)
                tracked = method in METHODS
                state, item = worker.run(rule, audit=tracked, keep=tracked)
                full[name] = item
                if tracked:
                    matched[name] = worker, rule
                if method in ("s18", "guarded") and (
                    not item["has_core"] or state.log[:18] != first.log[:18]
                ):
                    raise ValueError("Dropped a protected fit")
                if method == "s00":
                    verify_anchor(state, item, reference[label], models[item["model"]])
                sessions[method] = state
            # No adaptive policy or selection procedure can see this diagnostic.
            prior = profiles.Archive(data, reference["D"], reference[label])
            audit = lattice.Lattice(prior)
            world = audit.world()
            for method, state in sessions.items():
                check = market.execute(prior, rules[method])
                if state.log != check.log or state.trace != check.trace:
                    raise ValueError("Counterfactual replay differs from live choices")
                if method in ("learned", "guarded") and (
                    world.reserve[planning.address(world, rules[method])] != state.best
                ):
                    raise ValueError("Dynamic program and live policy diverged")
            curve = [sessions[t].best for t in SWEEP] + [first.best]
            if curve != world.splits.tolist():
                raise ValueError("Split replay differs")
            internal[label] = {
                "floor": min(curve),
                "distinct": audit.union,
                "common": len(first.log) + len(sessions["s00"].log) - audit.union,
                "attaining": [k for k, v in enumerate(curve) if v == min(curve)],
            }
    if not all(v["slots"] == market.BUDGET for v in full.values()):
        raise ValueError("Inadequate candidate supply for a matched comparison")
    cap = min(full[v]["trials"] for v in matched)
    for name, (worker, rule) in matched.items():
        _, paid = worker.run(rule, limit=cap, keep=True)
        if paid["ledger"]["order"] != full[name]["ledger"]["order"][: paid["slots"]]:
            raise ValueError("Trial cap changed an earlier action")
        if paid["trials"] != cap:
            raise ValueError("Trial budget mismatch")
        short[name] = paid
    return {
        "scale": engine.training.rms.tolist(),
        "constant": float(engine.full.y.mean()),
        "variance": float(engine.full.y.var()),
        "core": core,
        "models": models,
        "checks": checks,
        "complete": full,
        "prefix": short,
        "ceiling": internal,
        "trial_cap": cap,
        "unique_profiles": len(engine.solved),
        "unique_trials": sum(p.evaluations for p in engine.solved.values()),
    }


def _core(backend) -> market.Market:
    s = market.Market(backend)
    for _ in range(18):
        if not s.step(market.D):
            raise ValueError("Incomplete numerical core")
    return s
