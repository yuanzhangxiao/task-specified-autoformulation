"""Five simultaneous invitations, one fitted-evidence update, five more.

The specification-only control has exactly the same vocabulary, geometry,
screening and availability of informed starts. It never receives fit grades.
"""

from __future__ import annotations

from dataclasses import asdict

from . import decisions

ARMS = ("refit", "static", "feedback")
WIDTH = 5
WAVES = 2


def addressed(family: str, r: decisions.Request) -> bool:
    """Can this operator directly address the *kind* of missing witness?"""
    if r.q.role == "forbidden":
        return family in {"cut", "remove"}
    if r.reason in {"no_ordered_route", "no_possible_participant_influence"}:
        return family in {
            "drive",
            "join",
            "turnover",
            "tie",
            "return",
            "stage",
            "joint_transfer",
        }
    if r.reason in {"opposite_legs", "opposite_on_grid", "signed_route", "mixed_signs"}:
        return family in {"sign", "feedback", "turnover", "join", "oppose"}
    if r.action == "edit_response":
        return family in {
            "readout_balance",
            "anchor",
            "accumulator",
            "feedback",
            "reduction",
        }
    if r.reason == "activity_or_orientation":
        return family in {
            "orient",
            "tie",
            "turnover",
            "join",
            "shared_balance",
            "joint_transfer",
        }
    return (
        family
        in {
            "path": {"sign", "drive", "join"},
            "negative_path": {"sign", "feedback"},
            "weakening": {"feedback", "oppose", "joint_feedback", "joint_return"},
            "common_loss": {"supply", "tie", "share", "shared_balance"},
            "route_via": {"drive", "join", "turnover", "return", "joint_transfer"},
            "gain_via": {"drive", "join", "turnover", "return", "joint_transfer"},
            "removal_via": {"return", "tie", "shared_balance", "orient"},
            "exclusive_production": {"stage", "joint_pool", "joint_gated"},
            "accumulated_opposition": {
                "integrate",
                "oppose",
                "reduction",
                "accumulator",
            },
            "opposing_recovery": {
                "anchor",
                "oppose",
                "readout_balance",
                "accumulator",
                "feedback",
            },
        }[r.q.kind]
    )


def base_key(row: dict):
    """Rank within a family, allowing numerical and structural complexity to differ."""
    distance = row["distance"]
    return (
        row.get("rank", 0),
        row["screen"] if row["screen"] is not None else 0.0,
        distance["total"] if distance else 0,
        tuple(row["cost"]),
        row["key"],
    )


def choose(
    menu: dict,
    used: set,
    number: int,
    *,
    evidence: dict | None = None,
    history: tuple = (),
) -> list[dict]:
    """Cycle families per tier. Update priorities only in the feedback arm."""
    claims = menu["claims"]
    urgent = set()
    protect = set()
    requested = ()
    if evidence is not None:
        requested = decisions.requests(evidence["checks"])
        if not requested:
            raise ValueError("No scientific reason for another edit")
        for c in evidence["checks"]:
            fair = {k: c.get(k) for k in decisions.LABELS}
            if fair in claims and c["status"] == "consistent":
                protect.add(claims.index(fair))
        urgent = {claims.index(asdict(r.q)) for r in requested}
    elif history:
        raise ValueError("A static ranking may not use any history")
    bad = set()
    favored = set()
    for h in history:
        family = h["family"]
        if h["success"]:
            favored.add(family)
        else:
            bad.add(family)
    bad -= favored
    groups = {}
    for key, x in sorted(menu["options"].items()):
        if key != x["key"]:
            raise ValueError("Misidentified graph")
        if key in used:
            continue
        family = x["family"]
        miss = set(x["miss"])
        relevant = sum(addressed(family, r) for r in requested)
        priorities = (
            len(miss & protect),
            len(miss & urgent),
            len(miss),
            x["floor"] > 1e-12,
        )
        # Observationally ranked families have several independent bases. Rotate
        # those choices like other discrete choices of mechanism.
        if family == "readout_balance":
            bucket = (family, x["readout"]["link"])
        elif family == "shared_balance":
            bucket = (family, x["model"]["flows"][0]["shape"])
        else:
            bucket = (family, "")
        evidence_order = (-relevant, family in bad, family not in favored)
        groups.setdefault((priorities, bucket, evidence_order), []).append(x)
    queue = []
    for (tier, category, benefit), batch in sorted(groups.items()):
        for i, item in enumerate(sorted(batch, key=base_key)):
            d = item["distance"]
            rank = (
                tier,
                i,
                benefit,
                item["screen"] is None,
                item.get("rank", 0),
                (d["total"] if d else 0) if item["screen"] is None else item["screen"],
                item["source"] == "rebuild",
                tuple(item["cost"]),
                category,
                item["key"],
            )
            queue.append((rank, item))
    ordered = sorted(queue)
    if history and ordered:
        # Use at most half of the wave to deepen the best family. A new
        # structural gap never outranks the best remaining structural tier.
        promising = [(h["score"], h["family"]) for h in history if h["success"]]
        if promising:
            _, family = min(promising)
            eligible = [
                item
                for rank, item in ordered
                if rank[0] == ordered[0][0] and item["family"] == family
            ]
            first = eligible[: number // 2]
            selected = {x["key"] for x in first}
            return [*first, *(x for _, x in ordered if x["key"] not in selected)][
                :number
            ]
    return [v for _, v in ordered[:number]]


def progress(parent: dict, child: dict) -> tuple:
    changes = decisions.differences(parent["checks"], child["checks"])
    return (len(changes["passed"]), len(changes["softened"]))


def branch(parent: dict, wave: dict) -> str | None:
    """Branch only from a genuine, protected intermediate with a remaining task."""
    viable = []
    for key, v in sorted(wave.items()):
        grade = v.get("assessment")
        if not grade or not v["change"]["protected"]:
            continue
        close = grade["loss"] <= decisions.ceiling(parent["loss"])
        if close and grade["grade"] == "supported":
            return None
        if (
            not close
            or not decisions.requests(grade["checks"])
            or "model" not in v["option"]
        ):
            continue
        improved, soft = progress(parent, grade)
        if improved or soft or grade["loss"] < parent["loss"]:
            viable.append((-improved, -soft, grade["loss"], tuple(grade["cost"]), key))
    return min(viable)[-1] if viable else None


def history(parent: dict, wave: dict) -> tuple[dict, ...]:
    """A successful mutation improves fit or evidence without buying a regression."""
    scores = {}
    for item in wave.values():
        family = item["option"]["family"]
        v = item.get("assessment")
        benefit = (
            v
            and item["change"]["protected"]
            and (any(progress(parent, v)) or v["loss"] < parent["loss"])
        )
        candidates = scores.setdefault(family, [])
        if benefit:
            gain, softer = progress(parent, v)
            candidates.append(
                (
                    v["loss"] > decisions.ceiling(parent["loss"]),
                    -gain,
                    -softer,
                    v["loss"],
                )
            )
    return tuple(
        {"family": k, "success": bool(v), "score": min(v) if v else None}
        for k, v in sorted(scores.items())
    )
