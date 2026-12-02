"""Select a revision using independent whole events and protected criteria."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping


def select(
    evidence: Mapping[str, dict], alternatives: Iterable[str], *, incumbent: str
) -> dict:
    """Require an actual improvement and retain every previously passing guard."""
    choices = list(dict.fromkeys([incumbent, *alternatives]))
    base = evidence[incumbent]
    eligible = [incumbent]
    reasons = {incumbent: "incumbent"}
    tolerance = 1e-10
    for name in choices:
        row = evidence[name]
        if (
            row["protected"].keys() != base["protected"].keys()
            or not all(type(v) is bool for v in row["protected"].values())
            or not math.isfinite(row["curve_loss"])
            or row["curve_loss"] < 0
            or (row["witness_loss"] is None) != (base["witness_loss"] is None)
            or (
                row["witness_loss"] is not None
                and (not math.isfinite(row["witness_loss"]) or row["witness_loss"] < 0)
            )
        ):
            raise ValueError("Selection evidence must be comparable and finite")
        if name == incumbent:
            continue
        lost = [
            k for k, v in base["protected"].items() if v and not row["protected"][k]
        ]
        if lost:
            reason = "Lost " + ", ".join(sorted(lost))
        elif row["witness_loss"] is None:
            reason = "No measurable selection witness"
        elif row["curve_loss"] > base["curve_loss"] + tolerance:
            reason = "Mean curve error increased"
        elif row["witness_loss"] > base["witness_loss"] + tolerance:
            reason = "Mean witness loss increased"
        elif (
            row["witness_loss"] >= base["witness_loss"] - tolerance
            and row["curve_loss"] >= base["curve_loss"] - tolerance
        ):
            reason = "No improvement"
        else:
            reason = "Improved independent selection evidence with all guards preserved"
            eligible.append(name)
        reasons[name] = reason
    winner = min(
        eligible,
        key=lambda k: (
            evidence[k]["witness_loss"] or 0,
            evidence[k]["curve_loss"],
            evidence[k]["added_parameters"],
            choices.index(k),
        ),
    )
    return {"chosen": winner, "eligible": eligible, "reasons": reasons}
