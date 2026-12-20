"""Bounded search and selection from the fitting complement alone."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from statistics import fmean, stdev

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.peak_preservation import fit as preservation

from . import audit, dynamics, estimate, structure

FAMILIES = {
    "direct": {"interact": False},
    "coupled": {"interact": True},
    "routed": {
        "interact": True,
        "intermediate": True,
        "speed": "level",
        "adapt": "feedback",
    },
}

# Budget per finalist, shared by all hypotheses and packet descriptions.
ROUNDS = ((65, 0.0, 0.0), (30, 0.5, 0.0), (30, 0.5, 2.0))


def identity():
    paths = [
        Path(__file__),
        *(Path(module.__file__) for module in (audit, dynamics, estimate, structure)),
    ]
    return {
        "protocol": "closed-response-1",
        "upstream": preservation.identity(),
        "lib": {p.name: content_hash(p.read_text()) for p in paths},
    }


def shortlist(order):
    """Keep all response orders for screening but only four plus the smallest
    chain per binding for the more expensive whole-event fits."""
    batches = {}
    for i, item in enumerate(order):
        g = item["graph"]
        key = tuple(g["targets"])
        part = batches.setdefault(key, [])
        if len(part) < 4 or g["depth"] == g["slow"] == 1:
            part.append(i)
    return sorted(i for part in batches.values() for i in part)


def select(trials, method="protected"):
    good = {
        i: r
        for i, r in trials.items()
        if r.get("audit", {}).get("eligible") and not r["metrics"]["domains"]
    }
    if not good:
        return None
    best = min(good, key=lambda i: (good[i]["metrics"]["nmse"], i))
    if method == "loss_only":
        return best
    ref = good[best]["metrics"]
    err = ref["losses"]
    tolerance = stdev(err) / len(err) ** 0.5 if len(err) > 1 else 0.0
    allowed = [
        i for i, r in good.items() if r["metrics"]["nmse"] <= ref["nmse"] + tolerance
    ]

    def rank(key):
        vals = good[key]["metrics"]
        graph = good[key]["model"]["graph"]
        # Rare intervention successes precede the many possible matched
        # comparisons between schedules of the dominant pulse.
        failures = sum(not q["resolved"] for q in vals["secondary"])
        return (
            failures,
            sum(vals["misses"].values()),
            vals["pairs"] - vals["resolved"],
            dynamics.dimensions(graph) + len(dynamics.names(graph)),
            vals["nmse"],
            key,
        )

    return min(allowed, key=rank)


def _fit(c, rows, shared, candidate, ports, template, root, key, tag):
    g = candidate["graph"] | FAMILIES[template] | {"ports": ports}
    start = estimate.initial(candidate, g)
    obj = None
    out = {}
    previous = key
    for step, (budget, weight, cone) in enumerate(ROUNDS):
        name = f"{tag}-{step}"

        def train(x=start, n=budget, m=weight, h=cone):
            nonlocal obj
            if obj is None:
                obj = estimate.Objective(c, rows, g, shared)
            try:
                model = estimate.optimize(obj, x, budget=n, turns=m, cone=h, pair=0.25)
                metrics = estimate.quality(c, rows, model, shared)
                if abs(metrics["nmse"] - fmean(metrics["losses"])) > 1.0e-9:
                    raise ArithmeticError("Undefined training error")
                return {
                    "model": model,
                    "audit": audit.check(c, model),
                    "metrics": metrics,
                }
            except ArithmeticError as exc:
                return {"failure": str(exc)}

        result = locks.stage(root, name, previous, train)
        out[name] = result
        if "model" not in result:
            break
        previous = content_hash([previous, result])
        start = dynamics.vector(g, result["model"]["coefficients"])
    return out


def decision(trials):
    keys = {"protected": select(trials), "loss_only": select(trials, "loss_only")}
    for kind in FAMILIES:
        keys[kind] = select(
            {i: r for i, r in trials.items() if i.startswith(kind + "-")}
        )
    keys["unshaped"] = select({i: r for i, r in trials.items() if i.endswith("-0")})
    return keys


def fit(root: Path, text: str, rows: list[dict]):
    with _lock(root):
        public = content_hash([text, rows])
        key = locks.pin(root, {"public": public}, identity())
        c = locks.stage(root, "contract", key, lambda: structure.contracts(text, rows))
        info = {
            "public": public,
            "contract": c,
            "scientific_assessment": "unresolved",
            "plan": key,
            "training_only": True,
        }
        if c["status"] != "ready":
            return sealed_write(
                root / "decision.json", info | {"choices": {}, "trials": {}}
            )
        scores = locks.stage(
            root, "all", key, lambda: {"table": structure.screen(c, rows)}
        )
        options = structure.ports(c)
        shortlist_ix = shortlist(scores["table"])
        design = content_hash([key, scores, shortlist_ix, options])
        data = estimate.signals(c, rows)
        results = {}
        for i, j, kind in product(shortlist_ix, range(len(options)), FAMILIES):
            tag = f"{kind}-{i:02d}-{j:02d}"
            results.update(
                _fit(
                    c,
                    rows,
                    data,
                    scores["table"][i],
                    options[j],
                    kind,
                    root,
                    design,
                    tag,
                )
            )
        info.update(
            {
                "design": design,
                "nominations": shortlist_ix,
                "ports": options,
                "choices": decision(results),
                "trials": results,
            }
        )
        return sealed_write(root / "decision.json", info)
