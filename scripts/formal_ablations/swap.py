"""Replace one three-slot operation source. Re-run every affected later decision."""

from __future__ import annotations

from pathlib import Path

from scripts.coupled_revision import effort, protocol, records, trial
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.protected_rehearsal import alignment, frontier, joint, policy, run, search


def _copy(origin: Path, job: search.Search, prefix: dict, tag: str) -> None:
    """Share original receipt bytes only before the change or for an identical slot."""
    digests = prefix["receipts"]
    if tag not in digests:
        return
    if Path(tag).name != tag:
        raise ValueError("Unrecognized checkpoint")
    src = ids.read(origin / (tag + ".json"), digests[tag])
    dest = ids.write(
        job.folder / (tag + ".json"), {k: v for k, v in src.items() if k != ids.DIGEST}
    )
    records.same(src, dest, "Different replay receipt")


def _fit(
    job: search.Search, refs: list, refit: list, j: int, tag: str, card: dict | None
):
    """Use the frozen nonlinear solver, coordinates, audits and rejection rules."""
    if card is None:
        return {
            "tag": tag,
            "status": "no_eligible_equation",
            "calls": 0,
            "audits": [],
            "term": None,
        }, []
    term = card["term"]
    inc = refs[-1]
    m, coords = effort.coordinates(job.study.team, inc["model"], refit, j, term, None)
    result = job.save(
        tag,
        [m, coords, [q["id"] for q in refs], trial.LIMIT],
        lambda: effort._attempt(
            job.study, job.grid, refs[0], inc, m, coords, j, trial.LIMIT, tag
        ),
    )
    log, accepted = search.screen_slot(result, refs)
    return log | {"term": term, "from": inc["id"]}, accepted


def swapped(
    job: search.Search,
    origin: Path,
    prefix: dict,
    refs: list,
    label: str,
    menu: dict,
    source: str,
    slots: list,
    *,
    share: bool,
):
    """Keep the start/block unchanged for identical terms at the same site."""
    logs, admitted, common = [], [], []
    originals = {x["tag"]: x for x in prefix["slots"]}
    for j, current, base in zip(slots, menu[source], menu["bank"], strict=True):
        tag = f"{label}-slot{j}"
        prior = originals[tag]
        if (base["term"] if base else None) != prior["term"]:
            raise ValueError("Original ranking does not explain an attempted edit")
        if share and current == base and tag in prefix["receipts"]:
            _copy(origin, job, prefix, tag)
            value = ids.read(job.folder / (tag + ".json"), prefix["receipts"][tag])
            record, choices = search.screen_slot(value["value"], refs)
            record |= {"term": prior["term"], "from": refs[-1]["id"]}
            records.same(record, prior, "Inconsistent guard on shared slot")
            common.append(j)
        else:
            record, choices = _fit(job, refs, menu["refit"], j, tag, current)
        logs.append(record)
        admitted.extend(choices)
    earlier = [v["term"] for v in menu[source] if v]
    info = {k: menu[k] for k in ("costs", "activation")}
    info["shared"] = common
    return logs, admitted, earlier, info


def replace(
    job: search.Search,
    origin: Path,
    prefix: dict,
    step: int,
    menu: dict,
    source: str,
    *,
    share: bool = True,
) -> dict:
    """The early intervention can change the second site and its fitted incumbent."""
    if step not in (0, 1) or source not in ("bank", "20b", "combined"):
        raise ValueError("Invalid treatment")
    refs = alignment._anchors(origin, prefix)
    if prefix["stages"]["simple"]["id"] != prefix["stages"]["refit"]["id"]:
        refs.pop()
    records.same(refs[-1], prefix["stages"]["refit"], "Unmatched refit stage")
    keep = ("refit", "expand0") if step else ("refit",)
    stages = {k: prefix["stages"][k] for k in ("parent", "refit")}
    logs = [s for s in prefix["slots"] if s["tag"].startswith(keep)]
    profiles = {k: v for k, v in prefix["profiles"].items() if k.startswith(keep)}
    for record in logs:
        _copy(origin, job, prefix, record["tag"])
    pool, provisional = [refs[-1]], refs.copy()
    if step:
        extras = [
            x
            for x in frontier.recover(origin, prefix)
            if x["id"].startswith("expand0-")
        ]
        pool.extend(extras)
        if extras:
            provisional.append(min(extras, key=policy.error))
    previous = []
    for i in range(step, 2):
        label = f"expand{i}"
        slots = (protocol.WIDE, protocol.FINAL)[i]
        if i == step:
            history, accepted, previous, info = swapped(
                job,
                origin,
                prefix,
                provisional,
                label,
                menu,
                source,
                slots,
                share=share,
            )
        else:
            history, accepted, previous, info = search.round_of_fits(
                job, label, provisional, slots, None, previous
            )
        profiles[label] = info
        logs.extend(history)
        pool.extend(accepted)
        if accepted:
            provisional.append(min(accepted, key=policy.error))
    stages["expanded"] = min(pool, key=policy.error)
    stages["simple"] = policy.simplest(pool)
    if stages["simple"]["id"] != refs[-1]["id"]:
        refs.append(stages["simple"])
    profiles["pool"] = [
        {"id": x["id"], "nmse": policy.error(x), "cost": list(policy.cost(x))}
        for x in pool
    ]
    return joint.prefix(
        locks.plain(
            {
                "grid": job.grid,
                "stages": stages,
                "anchors": [v["id"] for v in refs],
                "profiles": profiles,
                "slots": logs,
                "receipts": run.receipts(job.folder),
            }
        )
    )
