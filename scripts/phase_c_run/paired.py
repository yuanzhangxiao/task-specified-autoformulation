"""Summarize all matched schedules, retaining simultaneous auxiliary changes."""

from __future__ import annotations

import math

from autoformalism.research.common_input_revision import schedule_pairs


def summarize(events: list[dict], curves: list[dict]) -> list[dict]:
    """Post-selection training diagnostics. Orient using input design alone."""
    actual = {e["trajectory_id"]: e for e in events}
    replay = {r["id"]: r for r in curves}
    if set(actual) != set(replay):
        raise ValueError("The same events are required on both sides")
    result = []
    for u in sorted(events[0]["inputs"]):
        for pair in schedule_pairs(events, u):
            a, b = pair["off"], pair["on"]
            left, right = actual[a], actual[b]
            start = pair["start"]
            aa, bb = replay[a], replay[b]
            for y in sorted(left["targets"]):
                obs = [
                    v - z
                    for z, v in zip(
                        left["targets"][y], right["targets"][y], strict=True
                    )
                ]
                pred = [
                    v - z
                    for z, v in zip(
                        aa["fit"][aa["method"]][y],
                        bb["fit"][bb["method"]][y],
                        strict=True,
                    )
                ]
                if len(obs) != len(pred):
                    raise ValueError("Unaligned observed and predicted contrasts")
                i = max(range(start, len(obs)), key=lambda j: abs(obs[j]))
                denom = math.hypot(*obs[start:])
                error = math.hypot(*(pred[j] - obs[j] for j in range(start, len(obs))))
                joint = [
                    key
                    for key in pair["changed_auxiliaries"]
                    if left["auxiliaries"][key][: i + 1]
                    != right["auxiliaries"][key][: i + 1]
                ]
                result.append(
                    {
                        "pair": [a, b],
                        "target": y,
                        "input": u,
                        "time": left["time"][i],
                        "index": i,
                        "observed": obs[i],
                        "predicted": pred[i],
                        "relative_error": error / denom if denom else None,
                        "auxiliaries": joint,
                        "all_auxiliaries": pair["changed_auxiliaries"],
                    }
                )
    return result
