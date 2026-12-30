"""Challenge the independent metrics and promotion decision without a service."""

import json

import pytest

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount, registry
from tests.test_scratch_transfer_registry import prepare, write_manifest


def crossed():
    return [
        {
            "slot": str(i),
            "schedule": {
                "initial": {"position": 1},
                "time": [0, 1],
                "covariates": {},
                "inputs": {"drive": [0, i // 2]},
                "auxiliaries": {"load": [0, i % 2]},
            },
        }
        for i in range(4)
    ]


def test_independent_factorial_and_fallback_checks():
    qs = crossed()
    slots = recount._factorial(qs)
    responses = {}
    for name, q in slots.items():
        responses[name] = {
            "forecast": {
                "selected": "m",
                "served": "persistence",
                "issues": ["failed"],
                "supported": False,
                "curve": {
                    "time": [0, 1],
                    "targets": {"position": [1, 1]},
                    "fallback": True,
                },
            },
            "design": ids.content_hash(q),
        }
    block = {"responses": responses, "model": "model"}
    args = block, slots, {"position": "nonnegative"}, {"formal": True, "model": "model"}
    assert len(recount._forecast(*args)) == 4
    responses["0"]["forecast"]["curve"]["targets"]["position"][-1] = 2
    with pytest.raises(ValueError, match="persistence"):
        recount._forecast(*args)
    qs[-1]["schedule"]["inputs"]["drive"] = [0, 0]
    with pytest.raises(ValueError, match="contrast"):
        recount._factorial(qs)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(p.encode(data))
    return p.sha(path)


def test_recount_requires_both_pins_and_retains_every_arm(tmp_path):
    import shutil
    import statistics

    base = tmp_path / "panel"
    out = tmp_path / "run"
    packet = prepare(base, signal=True)
    batch = crossed()
    templates = []
    methods = {}
    truth = {}
    files = []
    for name in ("one", "two"):
        item = json.loads(json.dumps(packet).replace("/box/", "/" + name + "/"))
        item["id"] = name
        shutil.copytree(base / "public/box", base / "public" / name)
        folder, _ = registry.public_paths(base, item)
        raw = p.read(folder / "train.json")["value"]["rows"]
        scale = statistics.pvariance(x for r in raw for x in r["targets"]["position"])
        inputs = {"packet": folder.name, "batch": batch}
        item["sha256"]["schedules"] = _write(base / item["schedules"], inputs)
        templates.append(item)
        truth[name] = {
            "family": name,
            "training_variance": {"position": scale},
            "targets": {"position": [[1, 1]] * 4},
        }
        methods[name] = {}
        for arm in registry.ARMS:
            model = "m" + arm
            methods[name][arm] = {"formal": True, "model": model, "invitation": True}
            error = 0 if arm.startswith("successor") else 0.1
            response = {
                "selected": "m",
                "served": "m",
                "issues": [],
                "supported": True,
                "curve": {
                    "time": [0, 1],
                    "targets": {"position": [1, 1 + error]},
                    "fallback": False,
                },
            }
            rows = {
                s["slot"]: {
                    "forecast": response,
                    "design": ids.content_hash(s["schedule"]),
                }
                for s in batch
            }
            path = f"{name}/{arm}/forecasts.json"
            pin = _write(out / "issued" / path, {"model": model, "responses": rows})
            files.append({"id": name, "arm": arm, "path": path, "sha256": pin})
    manifest = write_manifest(base, *templates)
    lock = {"arms": list(registry.ARMS), "records": files, "manifest_sha256": manifest}
    raw = _write(out / "issued/lock.json", lock)
    p.save(out / "issued/submission.json", {"training": "test", "submission": lock})
    tag = p.save(out / "analysis/training.json", {"training": "test", "cases": methods})
    reference = tmp_path / "post.json"
    digest = _write(reference, {"systems": truth})
    args = base, out, tag, raw, reference, digest
    check = recount.run(*args)
    assert check["assessment"]["meets_registered_conditions"]
    assert check == recount.run(*args)
    with pytest.raises(ValueError, match="digest"):
        recount.run(*args[:-1], "1" * 64)
    with pytest.raises(ValueError, match="digest"):
        recount.run(base, out, tag, "f" * 64, reference, digest)
    (out / "issued" / files[0]["path"]).write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        recount.run(*args)


def test_one_adverse_family_or_lost_support_blocks_promotion():
    baseline = {
        "material": "gain",
        "families": {"leave_range": [-0.03, -0.01]},
        "delta": -0.02,
    }
    fields = {
        "frozen_formal_lost": 0,
        "frozen_support_lost": 0,
        "frozen_new_fallback": 0,
    }
    pairs = {"successor-" + s: {"nmse": baseline} for s in ("frozen", "library")}
    summary = {"comparisons": pairs}
    assert recount.outcome(summary, fields)["meets_registered_conditions"]
    for key in fields:
        assert not recount.outcome(summary, fields | {key: 1})[
            "meets_registered_conditions"
        ]
    pairs["successor-library"]["nmse"] = baseline | {
        "families": {"leave_range": [-0.1, 0.01]}
    }
    assert not recount.outcome(summary, fields)["meets_registered_conditions"]
