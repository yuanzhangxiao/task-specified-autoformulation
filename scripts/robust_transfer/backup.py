"""Rank previous equations and lock the deployment order using training only."""

from __future__ import annotations

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.function_revision import audit, trials
from scripts.graph_release import locks
from scripts.joint_fitting import recovery
from scripts.model_discovery import protect
from scripts.verification_feedback import decisions, evidence

from . import invariant, menu, models, solver

EXTRA = ("backup", "invariant", "shield", "combined")
ARMS = (*menu.ARMS, *EXTRA)
MAX_ARCHIVE = 5


def name(point: dict | None) -> str:
    return "none" if point is None else "fit-" + ids.content_hash(point)


def identity(point: dict) -> str:
    """Group exact repeated realizations regardless of their training metadata."""
    return ids.content_hash(
        [
            point.get("model"),
            point.get("readout"),
            point.get("addition"),
            point["result"]["theta"],
        ]
    )


def protects(parent: dict | None, alt: dict) -> bool:
    """Even an unsupported substitute must respect the original binding successes."""
    if not parent:
        return True
    a, b = (p["review"]["checks"] for p in (parent, alt))
    return (
        decisions.differences(a, b)["protected"]
        and not any(x["was_matched"] for x in protect.event_changes(a, b))
        and not any(x["lost"] for x in audit.intervals(a, b))
    )


def authenticate(problem, point: dict) -> dict:
    """Do not promote a saved loss with a different set of equations or effects."""
    t = problem.data
    if "readout" in point:
        fit = {"option": {"readout": point["readout"]}, "result": point["result"]}
        refreshed = evidence.evaluate(t, problem.context, fit)
    else:
        raw, term = point["model"], point["addition"]
        f = models.build(t.brief, raw, term)
        p = models.allowed(t, f, point["result"]["theta"], term is not None)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            replay = recovery.assess(t.brief, t.data, f, p)
        trials._check(point["result"], replay)
        refreshed = models.review(problem, raw, term, replay)
    if "review" in point and any(
        point["review"][k] != refreshed[k] for k in ("checks", "grade")
    ):
        raise ValueError("Archived obligations changed")
    return locks.plain(point | {"review": refreshed})


def collection(problem, pool: dict, incumbents: list[dict | None]) -> list[dict]:
    """The initial pool and decisions of the same policy only. No control fits."""
    catalog = {}
    for p in incumbents:
        if p is not None:
            catalog.setdefault(identity(p), p)
    for row in pool["trials"].values():
        candidate = {
            "source": "construction",
            "slot": "initial",
            **row["option"],
            "addition": None,
            "result": row["result"],
        }
        catalog.setdefault(identity(candidate), candidate)
    return [authenticate(problem, p) for p in catalog.values()]


def order(
    mode: str, primary: dict | None, catalog: list[dict], numeric: dict
) -> list[dict]:
    if mode not in ARMS:
        raise ValueError("Unknown deployment mode")
    if mode in menu.ARMS:
        return []
    reserve = []
    if mode != "invariant":
        eligible = {
            identity(p): p
            for p in catalog
            if (not primary or identity(p) != identity(primary))
            and protects(primary, p)
        }
        for key in sorted(
            eligible,
            key=lambda k: (eligible[k]["result"]["loss"], solver.size(eligible[k]), k),
        )[:MAX_ARCHIVE]:
            row = eligible[key]
            reserve.append({"id": name(row), "value": row})
    if mode != "backup" and numeric["fitted"] is not None:
        index = sum(
            v["value"]["result"]["loss"] <= numeric["omission_loss"] for v in reserve
        )
        item = numeric["fitted"]
        reserve.insert(
            index, {"id": "invariant-" + ids.content_hash(item), "value": item}
        )
    return reserve


def package(problem, parent, panel, mode, catalog, numeric):
    arm = "compact" if mode == "combined" else mode
    point = menu.choice(panel, parent, arm) if arm in menu.ARMS else parent
    return {
        "mode": mode,
        "selected": point,
        "primary": name(point),
        "supported": menu.supported(problem, point),
        "alternatives": order(mode, point, catalog, numeric),
    }


def verify(route: dict) -> list[str]:
    """Check route identities, including the no-model case."""
    mode = route["mode"]
    if (
        mode not in ARMS
        or route["primary"] != name(route["selected"])
        or type(route["supported"]) is not bool
        or (route["selected"] is None and route["supported"])
    ):
        raise ValueError("Changed primary")
    seen = []
    nfit = nnumeric = 0
    for item in route["alternatives"]:
        key, value = item["id"], item["value"]
        if key == route["primary"] or key in seen:
            raise ValueError("Repeated alternate")
        if key == "invariant-" + ids.content_hash(value) and mode in (
            "invariant",
            "shield",
            "combined",
        ):
            nnumeric += 1
        elif (
            key == name(value)
            and value is not None
            and mode in ("backup", "shield", "combined")
        ):
            nfit += 1
            if not protects(route["selected"], value):
                raise ValueError("Lost protected claim")
        else:
            raise ValueError("Unauthorized substitute")
        seen.append(key)
    if nnumeric > 1 or nfit > MAX_ARCHIVE:
        raise ValueError("Excessive forecast attempts")
    return seen


def train_backups(problem, pool, incumbents):
    catalog = collection(problem, pool, incumbents)
    stats = invariant.train(problem.data)
    return catalog, stats
