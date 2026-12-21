"""Can the old and new shapes work together on a coupled equation?

This control keeps the original equation selection, one-term projection,
stopping rule, paired search and nonlinear checks. Only the menu changes.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen import assemble, audit, coupled, protected, safeguards, tandem
from scripts.shape_screen.review import summary

from . import arity, search


def menus(forms: list[str] | None) -> dict[str, tuple[str, ...]]:
    """Keep each source isolated as a positive replay control for the same solver."""
    if forms is None:
        return {
            "starter": search.SEED,
            "extra": search.CURVES,
            "three_shapes": search.families("three_shapes", 0),
            "wide": search.families("wide", 0),
        }
    if not forms:
        return {}
    return {
        "isolated": tuple(forms),
        "arity": search.families("proposed", 0, tuple(arity.substitutes(forms))),
        "proposed": search.families("proposed", 0, tuple(forms)),
        "combined": search.families("combined", 0, tuple(forms)),
    }


def _test(folder, key, entry, packet, record, rows, panel, forms):
    """Test one menu and preserve all cases where protection could not run."""
    location = entry["location"]
    n = entry["parts"]
    supplied = {"location": location, "port": entry["port"], "forms": list(forms)}
    single = protected.replay(folder, key, panel, packet, record, rows, n, supplied)
    data = {"forms": list(forms), "status": single["status"]}
    if single["status"] != "checked":
        return data
    first = single["sites"][location]["proposed"]
    data.update({"base": single["base"], "one": first, "two": None})
    if first["index"] is not None:
        return data
    box = safeguards.case(record, rows, packet)
    data["two"] = tandem.trial(
        box, record, n, location, "proposed", single, tuple(forms), folder, key
    )
    return data


def verify_replay(item: dict, single: dict, pair: dict, site: str, arm: str) -> None:
    """Isolated menus must exactly recover the original results, including skips."""
    if item["status"] != single["status"]:
        raise ValueError("Changed protection status")
    if item["status"] == "checked" and (
        item["base"] != single["base"]
        or item["one"] != single["sites"][site][arm]
        or item["two"] != pair.get(site, {}).get(arm)
    ):
        raise ValueError("Isolated menu failed to reproduce earlier decisions")


def identity() -> dict:
    return {
        "previous": protected.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in map(Path, (__file__, tandem.__file__, arity.__file__))
        },
    }


def study(screen: Path, public: Path, root: Path, mode: str) -> dict:
    """Rebind only shapes at the original locations. No new requests are made."""
    if mode not in ("fixed", "generated"):
        raise ValueError("Invalid study mode")
    parents = assemble.index(screen / "source")
    choices, sc = summary(screen, "suite")
    targets, tc = summary(screen, "extra", "index")
    generated = mode == "generated"
    ideas = audit.suggestions(screen / "extra", choices, parents) if generated else {}
    one, oc = summary(screen, "proposed-protected" if generated else "protected")
    two, pc = summary(screen, "proposed-pairs" if generated else "tandem")
    if (
        parents["artifact_sha256"] != sc["parents"]
        or tc["selection"] != choices["artifact_sha256"]
        or targets["parents"] != sc["parents"]
        or sealed_read(screen / "extra/plan.json")["code"] != coupled.identity()
        or oc != {"screen": tc["selection"], "proposals": ideas}
        or pc["one"] != one["artifact_sha256"]
    ):
        raise ValueError("Changed selection, proposals or prior decisions")
    code = identity()
    with _lock(root):
        pin = locks.pin(
            root,
            {
                "batch": targets["artifact_sha256"],
                "prior": two["artifact_sha256"],
                "mode": mode,
            },
            code,
        )
        tasks = {}
        for name, entry in targets["tasks"].items():
            if "label" not in entry:
                continue
            ref = parents["tasks"][name]
            tag = ref["public"]
            record, rows, _ = assemble.load(screen / "source", public, name, ref)
            text, _ = assemble.read_public(public / name, tag)
            report = sealed_read(screen / "suite" / tag / "report.json")
            decision = choices["tasks"][name]
            panel = report["value"]["screens"][-1] | {"sites": decision["locations"]}
            if (
                report["artifact_sha256"] != decision["digest"]
                or entry["public"] != tag
                or decision["action"] != "ask"
                or panel["sites"] != [entry["location"]]
                or panel["parts"] != entry["parts"]
            ):
                raise ValueError("Unexpected equation or integration resolution")
            tasks[name] = {}
            for arm, forms in menus(
                ideas[name]["forms"] if generated else None
            ).items():
                key = content_hash([pin, tag, entry, arm, list(forms)])
                target = root / tag / arm
                with _lock(target):
                    work = partial(
                        _test, target, key, entry, text, record, rows, panel, forms
                    )
                    result = locks.stage(target, "result", key, work)
                if arm in ("starter", "extra", "isolated"):
                    verify_replay(
                        result,
                        one["tasks"][name],
                        two["tasks"].get(name, {}),
                        entry["location"],
                        "proposed" if generated else arm,
                    )
                tasks[name][arm] = result
                print(entry["label"], arm, result["status"], flush=True)
        if code != identity() or (
            generated and ideas != audit.suggestions(screen / "extra", choices, parents)
        ):
            raise ValueError("Study changed during fitting")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": tasks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("screen", "root", "public"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--mode", choices=("fixed", "generated"), required=True)
    print(study(**vars(cli.parse_args()))["artifact_sha256"])
