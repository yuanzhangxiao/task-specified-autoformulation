"""Create joint witnesses in the shared signed-process grammar.

All dispatch is on channel roles, observations, and graph requirements. A
recipe is a proposal; it has no authority to certify its own mechanisms.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import product

from scripts.feedback_paths.graph import Flow, Model, mediation
from scripts.feedback_paths.nominate import product as response

from .bounds import Observations, vanishes
from .requirements import Need


@dataclass(frozen=True)
class Idea:
    family: str
    label: str
    model: Model
    source: str = "algorithm"


def term(
    end: str, *factors: str, shape: str = "level", also: str = "", free: bool = False
) -> Flow:
    effects = (end, also) if also else (end,)
    return Flow(effects, shape, factors, free)


def expected(needs: tuple[Need, ...], s: str, t: str, pos: str, neg: str) -> int:
    """Use only an unambiguous direction for this particular edge or path."""
    return int(Need(pos, s, t) in needs) - int(Need(neg, s, t) in needs)


def sign(direction: int) -> str:
    return "-" if direction < 0 else "+"


def supplied(d: dict, needs: tuple[Need, ...]) -> list[str]:
    """Return formal and inferred drivers of this target."""
    return list(
        dict.fromkeys(
            [
                d["u"],
                *d["extra"],
                *(
                    n.source
                    for n in needs
                    if n.target == d["y"]
                    and n.source.startswith("u")
                    and n.kind
                    in (
                        "increases_rate",
                        "decreases_rate",
                        "adaptation",
                        "limited_production",
                    )
                ),
            ]
        )
    )


def links(ds: list[dict], needs: tuple[Need, ...], target: str) -> list[Flow]:
    """Signed coupling between measured states uses simulated values."""
    out = []
    for d in ds:
        s = d["y"]
        if target == s:
            continue
        action = expected(needs, s, target, "increases_rate", "decreases_rate")
        out.append(term(sign(action) + target, s, free=not action))
    return out


def feedback(
    ds: list[dict],
    needs: tuple[Need, ...],
    directions: dict,
    *,
    feed: bool,
    intercept: bool,
    damping: bool,
    rate: str,
    hidden_effect: int = 1,
    drive_memory: bool = True,
    width: str = "level",
    anchor: bool = False,
) -> Model:
    """Compose direct, delayed, self-regulating and cross-output terms together."""
    flows = []
    for i, d in enumerate(ds, 1):
        y, z = d["y"], f"z{i}"
        drivers = supplied(d, needs)
        loop = expected(needs, y, y, "positive_loop", "negative_loop") or -1
        out = hidden_effect
        if intercept:
            flows.append(term("+" + y, free=True))
        flows.extend(links(ds, needs, y))
        flows.append(term("-" + y, y))
        flows.append(
            term(sign(out) + y, z, shape=d["post"] if width == "post" else width)
        )
        for u in drivers:
            immediate = expected(needs, u, y, "increases_rate", "decreases_rate")
            response_sign = directions.get((u, y), 0)
            if (immediate or feed) and Need("exclusive_relay", u, y) not in needs:
                op = d["pre"] if rate == "pre" else rate
                direction = immediate or response_sign
                flows.append(term(sign(direction) + y, u, shape=op, free=not direction))
            if drive_memory:
                direction = expected(needs, u, y, "positive_relay", "negative_relay")
                if not direction and Need("adaptation", u, y) in needs:
                    direction = -response_sign
                if not direction and len(ds) > 1:
                    direction = immediate
                op = d["pre"] if rate == "pre" else rate
                flows.append(
                    term(sign(direction * out) + z, u, shape=op, free=not direction)
                )
        flows.append(term(sign(loop * out) + z, y))
        if damping:
            flows.append(term("-" + z, z))
        if anchor:
            flows.append(term("+" + z, free=True))
    return Model(("signed",) * len(ds), tuple(flows))


def feedback_ideas(ds: list[dict], needs: tuple[Need, ...], directions: dict):
    """Include leaky and integrating returns with and without a parallel drive."""
    for offset, out in product((False, True), (1, -1)):
        for direct in (True, False):
            for op in ("level", "pre", "sat", "log", "hill", "tanh"):
                label = f"response/{op}/base={offset}/through={out}/parallel={direct}"
                yield Idea(
                    "feedback" if op == "level" else "transformed",
                    label,
                    feedback(
                        ds,
                        needs,
                        directions,
                        feed=direct,
                        intercept=offset,
                        damping=True,
                        rate=op,
                        hidden_effect=out,
                    ),
                )
            for nonlinear in ("post", "sin", "tanh"):
                yield Idea(
                    "readout",
                    f"latent/{nonlinear}/base={offset}/parallel={direct}",
                    feedback(
                        ds,
                        needs,
                        directions,
                        feed=direct,
                        intercept=offset,
                        damping=True,
                        rate="level",
                        hidden_effect=out,
                        width=nonlinear,
                    ),
                )
            if direct:
                yield Idea(
                    "return",
                    f"return/base={offset}/through={out}",
                    feedback(
                        ds,
                        needs,
                        directions,
                        feed=True,
                        intercept=offset,
                        damping=True,
                        rate="level",
                        hidden_effect=out,
                        drive_memory=False,
                    ),
                )
    # Integration with a free set point is an alternative to exponential relaxation.
    for op, leak, parallel in product(
        ("pre", "level", "sat", "hill", "log"), (False, True), (True, False)
    ):
        yield Idea(
            "integral",
            f"integral/{op}/leak={leak}/parallel={parallel}",
            feedback(
                ds,
                needs,
                directions,
                feed=True,
                intercept=False,
                anchor=True,
                damping=leak,
                rate=op,
                drive_memory=parallel,
            ),
        )


def exchange_ideas(ds: list[dict], needs: tuple[Need, ...]):
    """An interaction can remove two quantities or transfer one to the other."""
    for law, both, leak, offset in product(
        ("preferred", "both", "squared", "saturated", "hill"),
        (False, True),
        (False, True),
        (False, True),
    ):
        flows = []
        for i, d in enumerate(ds, 1):
            y, z = d["y"], f"z{i}"
            op, factors = response(d["product"] if law == "preferred" else law, y, z)
            flows.append(
                term(("-" if both else "+") + y, *factors, shape=op, also="-" + z)
            )
            flows.extend(links(ds, needs, y))
            flows.append(term("-" + y, y))
            if offset:
                flows.append(term("+" + y, free=True))
            if both:
                flows.append(term("+" + z))
            if leak:
                flows.append(term("-" + z, z))
            for u in supplied(d, needs):
                flows.append(term("+" + (y if both else z), u))
        mode = "shared" if both else "transfer"
        yield Idea(
            mode,
            f"{mode}/{law}/leak={leak}/base={offset}",
            Model(("stock",) * len(ds), tuple(flows)),
        )


def cascade_ideas(ds: list[dict], needs: tuple[Need, ...]):
    """Apply resource gating, relay insertion and rate modulation independently.

    A source-dependent transfer consumes stock. One optional stage splits the
    transfer from its destination. An additional factor allows a modeled state
    to change the rate. The source, recipient and factor follow graph roles.
    """
    ys = [d["y"] for d in ds]
    for d in ds:
        y = d["y"]
        for u in supplied(d, needs):
            for staged in (True, False):
                hidden = ("stock", "stock") if staged else ("stock",)
                destination = "z2" if staged else y
                for modifier in (*ys, None):
                    for shape in ("level", "sat", "hill"):
                        args = (modifier, u, "z1") if modifier else (u, "z1")
                        for replenish, leak, base in (
                            (False, False, False),
                            (True, False, False),
                            (False, True, False),
                            (True, True, True),
                        ):
                            fs = [
                                term("-z1", *args, shape=shape, also="+" + destination)
                            ]
                            if staged:
                                fs.append(term("-z2", "z2", also="+" + y))
                            if replenish:
                                fs.append(term("+z1"))
                            if leak:
                                fs.append(term("-z1", "z1"))
                            for dep in ds:
                                t = dep["y"]
                                fs.extend(links(ds, needs, t))
                                fs.append(term("-" + t, t))
                                if base:
                                    fs.append(term("+" + t))
                                for other in supplied(dep, needs):
                                    if other != u:
                                        fs.append(term("+" + t, other, free=True))
                            tag = (
                                f"{u}>{y}/{modifier}/{shape}/{staged}/"
                                f"{replenish}/{leak}/{base}"
                            )
                            yield Idea(
                                "gated" if modifier else "pool",
                                tag,
                                Model(hidden, tuple(fs)),
                            )


def tie(flows: Iterable[Flow]) -> tuple[Flow, ...]:
    """Propose one shared gain when two rates contain an identical product.

    This is an explicit restriction of the candidate, never a change of units
    claimed as an equivalence. Ambiguous triple or signed effects remain separate.
    """
    bins = {}
    for f in flows:
        canonical = f.canonical({})
        bins.setdefault((canonical.shape, canonical.factors), []).append(canonical)
    tied = []
    for entries in bins.values():
        if (
            len(entries) == 2
            and all(len(f.effects) == 1 and not f.free for f in entries)
            and entries[0].effects[0][1:] != entries[1].effects[0][1:]
            and entries[0].factors
        ):
            tied.append(
                replace(entries[0], effects=entries[0].effects + entries[1].effects)
            )
        else:
            tied.extend(entries)
    return tuple(tied)


def closure(m: Model, ds: list[dict], obs: Observations) -> Model:
    """Propose boundary-respecting stock outflows and two-sided output rates."""
    stocks = {z for z, k in zip(m.z, m.hidden, strict=True) if k == "stock"}
    fs = [
        f
        for f in m.flows
        if not any(
            e[0] == "-" and e[1:] in stocks and not vanishes(f, e[1:])
            for e in f.effects
        )
    ]
    effects = {e for f in fs for e in f.effects}
    for d in ds:
        y = d["y"]
        if "-" + y not in effects and obs.floors[y, "+"] > 1e-14:
            fs.append(term("-" + y, y))
        if "+" + y not in effects and obs.floors[y, "-"] > 1e-14:
            fs.append(term("+" + y))
    return replace(m, flows=tuple(fs))


def insert_stage(model: Model, needs: tuple[Need, ...]):
    """Route an immediate positive transfer through a new, initialized stock."""
    if len(model.z) >= 2:
        return
    for n in needs:
        if n.kind != "exclusive_relay":
            continue
        if not mediation(model.edges, model.z, n.source, n.target)["bypass"]:
            continue
        for i, f in enumerate(model.flows):
            if "+" + n.target not in f.effects or n.source not in f.factors:
                continue
            new = f"z{len(model.z) + 1}"
            effects = tuple("+" + new if e == "+" + n.target else e for e in f.effects)
            flows = list(model.flows)
            flows[i] = replace(f, effects=effects)
            flows.append(term("-" + new, new, also="+" + n.target))
            for initial in ("stock", "zero"):
                yield Model((*model.hidden, initial), tuple(flows))


def sketches(
    seeds: dict[str, Model], ds: list[dict], needs: tuple[Need, ...], obs: Observations
):
    """Keep the LLM originals and explicit, auditable alternatives."""
    for key, m in sorted(seeds.items()):
        yield Idea("sketch", key, m, "qwen")
        closed = closure(m, ds, obs)
        for label, p in (
            ("tie+close", replace(closed, flows=tie(closed.flows))),
            ("tie", replace(m, flows=tie(m.flows))),
            ("close", closed),
        ):
            yield Idea("repair", key + "/" + label, p, "qwen_edit")
            for link in insert_stage(p, needs):
                yield Idea("repair", key + "/" + label + "/stage", link, "qwen_edit")
