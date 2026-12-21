"""Rebuild the competing equations and verify responses with target histories masked."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen import assemble, compare, diagnose, safeguards
from scripts.shape_screen.review import summary

from . import compete, joint, parents, search


def replay(box, target, edits, steps, expected):
    """Check that restoring the observations after simulation reproduces each loss."""
    spec = box["spec"]
    for item in edits:
        spec, key = search.append(spec, target, item["new_term"])
        if item["coefficient"] != key:
            raise ValueError("Different coefficient in the stored equation")
        spec["formula"]["parameters"][key] = item["value"]
    e = parents.engine(box, spec, steps)
    anonymous = [
        row.model_copy(
            update={"targets": {k: (v[0],) * len(v) for k, v in row.targets.items()}}
        )
        for row in e.rows
    ]
    records = [e.model.record(row) for row in anonymous]
    pred = e.model.run(records, e.vector(spec["formula"]["parameters"]))
    sd = np.array([diagnose._scales(box["rows"])[k] for k in e.names])
    data = {}
    for row, (y, _) in zip(e.rows, pred, strict=True):
        obs = diagnose.arrays([row.targets], e.names)
        data[row.trajectory_id] = {
            "pred": dict(zip(e.names, y.tolist(), strict=True)),
            "loss": diagnose._mse([y.T], obs, sd),
        }
    if not np.isclose(
        np.mean([v["loss"] for v in data.values()]), expected, rtol=1e-5, atol=1e-11
    ):
        raise ValueError("Masked training score failed to reproduce")
    return data


def _choice(trial):
    if trial["selected"] is None:
        return None
    item = trial["attempts"][trial["selected"]]
    if not item["preserved"] or item["status"] != "eligible for refit":
        raise ValueError("Selected change did not preserve the protected response")
    return item


def verify(screen: Path, public: Path, output: Path, mode: str) -> dict:
    """Produce one figure for each change of policy with two admitted revisions."""
    if mode not in ("fixed", "generated"):
        raise ValueError("Unknown study")
    batch, _ = summary(screen, "extra", "index")
    parents_ref = assemble.index(screen / "source")
    earlier, config = summary(output, "joint-" + mode)
    other, plan = summary(output, "compete-" + mode)
    if (
        set(earlier["tasks"]) != set(other["tasks"])
        or config["batch"] != batch["artifact_sha256"]
        or parents_ref["artifact_sha256"] != batch["parents"]
        or plan["prior"] != earlier["artifact_sha256"]
        or sealed_read(output / ("compete-" + mode) / "plan.json")["code"]
        != {
            "previous": joint.identity(),
            "driver": content_hash(Path(compete.__file__).read_text()),
        }
    ):
        raise ValueError("Changed intervention or search")
    target = output / ("interventions-" + mode)
    with _lock(target):
        pin = locks.pin(
            target,
            {"study": other["artifact_sha256"]},
            {
                "driver": content_hash(Path(__file__).read_text()),
                "chart": content_hash(Path(compare.__file__).read_text()),
            },
        )
        cases = []
        for name, arms in earlier["tasks"].items():
            entry = batch["tasks"][name]
            ref = parents_ref["tasks"][name]
            if set(arms) != set(other["tasks"][name]):
                raise ValueError("Missing menu")
            for key, previous in arms.items():
                new = other["tasks"][name][key]
                if new.get("choice") != "two" or previous["one"]["index"] is None:
                    continue
                record, rows, _ = assemble.load(screen / "source", public, name, ref)
                packet, _ = assemble.read_public(public / name, ref["public"])
                box = safeguards.case(record, rows, packet)
                alias = record["equations"]["symbols"]
                equation = {v: k for k, v in alias.items()}[entry["location"]]
                original = _choice(previous["one"])
                result = _choice(new["trial"])
                if not original or not result:
                    continue
                options = {
                    "Parent": ([], previous["base"]),
                    "One term": ([original["change"]], original["audit"]["nmse"]),
                    "Ranked pair": ([result["first"], result["change"]], new["nmse"]),
                }
                curves = {
                    tag: replay(box, equation, edits, 2 * entry["parts"], loss)
                    for tag, (edits, loss) in options.items()
                }
                for pair in result["protected"]:
                    data = compare.summarize(box, pair, curves)
                    if not np.isclose(
                        data["models"]["Ranked pair"]["peak"],
                        pair["candidate"],
                        rtol=1e-6,
                        atol=1e-9,
                    ):
                        raise ValueError("Different protected intervention")
                    file = f"case-{len(cases) + 1:02d}"
                    path = target / (file + ".png")
                    compare.chart(data, path)
                    result_ref = sealed_write(
                        target / (file + ".json"),
                        {"plan": pin, "data": data, "options": locks.plain(options)},
                    )
                    cases.append(
                        {
                            "task": name,
                            "arm": key,
                            "figure": path.name,
                            "digest": result_ref["artifact_sha256"],
                        }
                    )
        return sealed_write(target / "summary.json", {"plan": pin, "cases": cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("screen", "public", "output"):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("--mode", choices=("fixed", "generated"), required=True)
    print(verify(**vars(cli.parse_args()))["cases"])
