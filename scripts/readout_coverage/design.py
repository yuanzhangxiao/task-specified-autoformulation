"""Separate admissible role pairs from the earlier limited invitations."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import product

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.locks import plain
from scripts.process_evidence import balance, interpret, study
from scripts.process_evidence.coordinates import Link
from scripts.stationary_control import control, review


def inventory(case: study.Case) -> dict:
    """Scan the public role cross-product once, retaining reasons for abstention."""
    b = case.brief
    targets = {
        (c["source"], c["target"])
        for c in case.bound["process"]
        if c["kind"] == "adaptation"
    }
    veto = any(
        n.kind == "exclusive_relay" for n in interpret.needs(case.bound, "strict")
    )
    roles = {}
    for s, t in product(b.u, b.y):
        reasons = []
        try:
            # This member has only the common role, graph and preparation gates.
            Link("linear", "level", "linear", 1.0, s, t).validate(b)
        except ValueError as exc:
            reasons.append(str(exc))
        basic = not reasons
        if veto:
            reasons.append("exclusive_relay")
        if (s, t) not in targets:
            reasons.append("no_bound_adaptation")
        roles[f"{s}-{t}"] = {
            "source": s,
            "target": t,
            "compatible": basic,
            "reasons": reasons,
        }
    return {
        "binding": case.binding,
        "roles": roles,
        "controls": control.detect(b, case.rows, clean=True),
    }


def option(form: dict, start: int) -> dict:
    """Recover the original training arguments, separately from any fitted point."""
    return {
        "key": form["key"],
        "readout": form["readout"],
        "family": "observation",
        "screen": form["screen"],
        "origin": "",
        "arm": "extend",
        "focus": False,
        "start": start,
        "initial": form["seeds"][start],
    }


def _moment(item: tuple) -> tuple:
    score, spec, _ = item
    return score, spec.cost, spec.link, spec.drive, spec.feedback


def screen(case: study.Case, role: dict, observed: dict) -> dict:
    """Use a single invocation and preserve the returned link-diversified order."""
    if role["reasons"]:
        raise ValueError("Ineligible readout role")
    s, t = role["source"], role["target"]
    rows, tests = balance.shortlist(case.brief, case.data, s, t)
    orders = {}
    within = Counter()
    for rank, (score, spec, seeds) in enumerate(sorted(rows, key=_moment), 1):
        spec.validate(case.brief)
        if (
            (spec.source, spec.target) != (s, t)
            or spec in orders
            or not np.isfinite(score)
            or len(seeds) != 2
        ):
            raise ValueError("Invalid returned observation form")
        for p in seeds:
            spec.check(p)
        within[spec.link] += 1
        orders[spec] = (rank, within[spec.link])
    forms = []
    for index, (score, spec, seeds) in enumerate(rows, 1):
        readout = asdict(spec)
        rule, status = review.restriction(case, observed, {"readout": readout})
        rank, link_rank = orders[spec]
        forms.append(
            {
                "readout": readout,
                "key": ids.content_hash(readout),
                "seeds": seeds,
                "screen": score,
                "invitation": index,
                "raw_rank": rank,
                "within_link": link_rank,
                "restriction": status,
                "level": rule.level if rule else None,
            }
        )
    shapes = {
        (m["readout"]["link"], m["readout"]["drive"], m["readout"]["feedback"])
        for m in forms
    }
    if len(shapes) != len(forms):
        raise ValueError("Duplicate link, drive and feedback tuple")
    return plain({"regressions": int(tests), "forms": forms})


def nominations(screens: dict, job: dict) -> dict:
    """Account for every earlier ordinary readout and verify both exact seeds."""
    forms = {v["key"]: v for row in screens.values() for v in row["forms"]}
    old = {}
    for name, c in job["options"].items():
        if "readout" not in c or c["focus"]:
            continue
        k, j = c["key"], c["start"]
        if k not in forms or j not in (0, 1) or c != option(forms[k], j):
            raise ValueError("Missing or changed original readout start")
        labels = old.setdefault(k, [None, None])
        if labels[j] is not None:
            raise ValueError("Duplicate original start")
        labels[j] = name
    if any(None in pair for pair in old.values()):
        raise ValueError("Incomplete original starts")
    return old
