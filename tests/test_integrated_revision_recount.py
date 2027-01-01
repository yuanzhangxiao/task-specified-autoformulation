"""Two invented synthetic families, complete submission and a rejected alteration."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.information_revision import comparison as c
from scripts.information_revision import recount
from scripts.scratch_transfer.issue import _plain
from tests.test_scratch_transfer_registry import prepare, write_manifest


def synthetic(public, root):
    import shutil

    base = prepare(public)
    first = public / "public" / "box"
    labels = ["box", "renamed"]
    items = []
    names = sorted({name + ".s0" for pair in c.CONTRASTS for name in pair})
    records, service, jobs, measured, cases = [], {}, {}, {}, {}
    for key in labels:
        if key != "box":
            shutil.copytree(first, public / "public" / key)
        packet = public / "public" / key / Path(base["packet"]).name
        scales = c.variances(p.read(packet / "train.json")["value"]["rows"])
        events = {}
        x = {}
        y = {"position": [[0.0, float(i), 2.0] for i in range(4)]}
        for i in range(4):
            s = str(i)
            x[s] = {
                "time": [0.0, 1.0, 2.0],
                "initial": {"position": 0.0},
                "covariates": {},
                "inputs": {"drive": [float(i // 2)] * 3},
                "auxiliaries": {"load": [float(i % 2)] * 3},
            }
            events[s] = {
                "design": ids.content_hash(x[s]),
                "forecast": {
                    "served": "persistence",
                    "selected": "none",
                    "supported": False,
                    "issues": ["no_primary"],
                    "curve": {
                        "time": x[s]["time"],
                        "targets": {"position": [0.0, 0.0, 0.0]},
                        "fallback": True,
                    },
                },
            }
        schedule = {
            "packet": packet.name,
            "batch": [{"slot": s, "schedule": q} for s, q in x.items()],
        }
        qfile = public / "held" / key / "schedules.json"
        qfile.parent.mkdir(parents=True)
        item = base | {
            "id": key,
            "packet": packet.relative_to(public).as_posix(),
            "request": f"public/{key}/request.json",
            "schedules": f"held/{key}/schedules.json",
            "sha256": base["sha256"] | {"schedules": _plain(qfile, schedule)},
        }
        items.append(item)
        tag = key + "/s0"
        service[tag] = {}
        cases[key] = {}
        jobs[tag] = {
            "primary": dict.fromkeys(names, "none"),
            "supported": dict.fromkeys(names, False),
            "replacements": {key: [] for key in names},
            "models": dict.fromkeys(names, "mock"),
        }
        measured[key] = {"training_variance": scales, "targets": y, "family": key}
        for arm in names:
            path = f"{key}/{arm}/forecasts.json"
            f = root / "issued" / path
            receipt = p.save(
                f,
                {
                    "model": "mock",
                    "questions": ids.content_hash(schedule),
                    "responses": events,
                },
            )
            service[tag][arm] = p.save(
                root / "service" / key / (arm + ".json"),
                {
                    "forecast": receipt,
                    "model": "mock",
                    "rejected": {
                        key: [{"id": "none", "issues": ["no_primary"]}] for key in x
                    },
                },
            )
            records.append({"id": key, "arm": arm, "path": path, "sha256": p.sha(f)})
            row = c.scores(events, y, scales)
            for slot in row["events"]:
                row["events"][slot].update(events[slot]["forecast"])
                row["events"][slot]["fallback"] = True
            cases[key][arm] = row | {"sha256": p.sha(f), "model": "mock"}
    manifest = write_manifest(public, *items)
    path = root / "training/lock.json"
    training = p.save(path, {"manifest": manifest, "arms": names, "jobs": jobs})
    session = p.save(
        root / "issued/registration.json", {"source": p.sha(path), "training": training}
    )
    doc = {"version": 1, "arms": names, "records": records, "manifest_sha256": manifest}
    issued = _plain(root / "issued/lock.json", doc)
    submission = p.save(
        root / "issued/submission.json",
        {
            "training": training,
            "registration": session,
            "logs": service,
            "submission": doc,
        },
    )
    answer = public / "fake-reference.json"
    scored = public / "fake-check.json"
    gate = public / "release.json"
    ah, sh = _plain(answer, {"systems": measured}), _plain(scored, {"cases": cases})
    release = _plain(gate, {"issued": issued, "reference": ah, "scores": sh})
    return {
        "public": public,
        "root": root,
        "issued": issued,
        "submission": submission,
        "training": training,
        "answer": answer,
        "scored": scored,
        "answer_sha": ah,
        "scored_sha": sh,
        "release": gate,
        "release_sha": release,
    }


def test_one_frozen_evaluation(tmp_path):
    job = synthetic(tmp_path / "example", tmp_path / "receipt")
    out = tmp_path / "score"
    pin = recount.run(**job, dest=out)
    assert recount.run(**job, dest=out, verify=True) == pin
    report = p.load(out / "result.json", pin)
    assert report["largest_gap"] == 0 and report["policies"]["joint"]["routes"] == {
        "persistence": 8
    }
    assert report["changes"]["joint-reference"]["same_curve"] == 8
    assert report["comparisons"] == 15 * 2 * 9
    with pytest.raises(ValueError, match="release"):
        recount.run(**(job | {"issued": "0" * 64}), dest=out)
    sample = job["root"] / "issued/box/unchanged.s0/forecasts.json"
    sample.write_text("{}")
    with pytest.raises(ValueError, match="unpinned"):
        recount.run(**job, dest=out)


def test_counterfeit_route_and_metric():
    q = {"initial": {"y": 4.0}, "time": [0.0, 0.5]}
    f = {
        "curve": {"fallback": True, "time": q["time"], "targets": {"y": [4.0, 5.0]}},
        "issues": ["bad"],
        "selected": "p",
        "served": "persistence",
        "supported": False,
    }
    tr = [{"id": "p", "issues": ["bad"]}]
    for guess in (f, f | {"supported": True}):
        with pytest.raises(ValueError):
            recount._check(guess, q, {"y": "signed"}, ["p", "persistence"], tr, True)
    a = {"p": {"model": "q", "sha256": "tag", "nmse": 1.0}}
    b = deepcopy(a)
    b["p"]["nmse"] += 0.0001
    with pytest.raises(ArithmeticError):
        recount._compare(a, b)
