"""A new, wholly artificial training bundle and a separate release of inputs."""

from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.graph_completion import account, issuance, method, selector, single, study
from scripts.information_revision import upstream
from scripts.model_discovery import inputs
from tests.test_scratch_transfer_registry import prepare, write_manifest


def test_locked_panel_reverse_check_and_standalone(tmp_path: Path):
    public = tmp_path / "public"
    item = prepare(public)
    packet, request = public / item["packet"], public / item["request"]
    rows = inputs.load(packet, request).data.rows[:4]
    question = {
        "packet": packet.name,
        "batch": [
            {"slot": str(i), "schedule": integrate.inputs(r)}
            for i, r in enumerate(rows)
        ],
    }
    source = public / item["schedules"]
    item["sha256"]["schedules"] = p.digest(question)
    manifest = write_manifest(public, item)
    earlier, root = tmp_path / "earlier", tmp_path / "new"
    archive = upstream.run(public, manifest, earlier)
    args = (public, earlier, archive["digest"], root)
    result = study.run(*args)
    assert study.run(*args, verify=True) == result | {"reverse": True}
    assert not source.exists()
    summary = account.run(root, result["artifact"], tmp_path / "report")
    assert summary["cost"]["physical"]["distinct"] == 0
    assert summary == account.run(
        root, result["artifact"], tmp_path / "report", verify=True
    )
    case = p.load(root / "jobs/box/s0/case.json")
    old = p.load(earlier / "jobs/box/s0/case.json")
    assert all(
        m == {k: old["models"][selector.BASE][k] for k in m}
        for m in case["models"].values()
    )
    lock = p.load(root / "training/lock.json", result["artifact"])
    controls = tmp_path / "authority.json"
    controls.write_bytes(p.encode({"panels": {}}))

    def emit(verify=False, panel="dev"):
        return issuance.run(
            public,
            root,
            result["artifact"],
            controls,
            p.sha(controls),
            panel=panel,
            batch="original",
            verify=verify,
        )

    with pytest.raises(ValueError, match="released"):
        emit()
    row = {
        "questions": p.digest(question),
        "designs": {q["slot"]: p.digest(q["schedule"]) for q in question["batch"]},
    }
    release = {
        "phase": "schedules",
        "method": lock["method"],
        "protocol": method.version()["protocol"]["PLAN"],
        "panels": {
            "dev": {
                "training": {k: result[k] for k in ("artifact", "sha256")},
                "arms": lock["arms"],
                "manifest": manifest,
                "batches": {
                    "original": {"manifest": manifest, "records": {"box": row}},
                    "ordinary": {},
                    "stress": {},
                },
            },
            "fresh": {
                "training": {"artifact": "0" * 64, "sha256": "1" * 64},
                "batches": {},
            },
        },
    }
    controls.write_bytes(p.encode(release))
    with pytest.raises(ValueError, match="release"):
        emit(panel="fresh")
    source.parent.mkdir(parents=True)
    source.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Schedule"):
        emit()
    source.write_bytes(p.encode(question))
    out = root / "original/issued"
    start = emit()
    assert start["lock_sha256"] is None and not (out / "lock.json").exists()
    end = emit(True)
    assert start | {"lock_sha256": p.sha(out / "lock.json")} == end
    assert start["events"] == 4 * len(selector.ARMS)
    served = p.load(out / "box/crossfit.s0/forecasts.json")
    # More than a metric tie. With no invitation the exact prior model
    # and the response including the chosen fallback path must be preserved.
    assert all(
        served == p.load(out / "box" / (label + ".s0") / "forecasts.json")
        for label in selector.ARMS
    )
    alone = tmp_path / "one"
    fitted = single.fit(packet, request, alone)
    assert single.fit(packet, request, alone, verify=True) == fitted
    params = (packet, request, alone, fitted["pin"], question)
    current = single.predict(*params)
    assert current == single.predict(*params, reverse=True)
    for slot, rec in current["responses"].items():
        assert (
            rec["forecast"]["curve"] == served["responses"][slot]["forecast"]["curve"]
        )
    with pytest.raises(ValueError):
        single.predict(packet, request, alone, fitted["pin"], question | {"truth": {}})
    (root / "jobs/box/s0/models/crossfit.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        emit(True)
    with pytest.raises(ValueError, match="digest"):
        study.run(*args, verify=True)


def test_bad_ancestry_and_workspaces(tmp_path: Path):
    assert method.compatible(method.ARCHIVE, method.REPLAY)
    assert not method.compatible(method.ARCHIVE, "new")
    with pytest.raises(ValueError, match="disjoint"):
        study.run(tmp_path, tmp_path / "old", "", tmp_path / "inside")
    with pytest.raises(ValueError, match="original training"):
        study.jobs(tmp_path, tmp_path, "", {})
    with pytest.raises(ValueError, match="separate"):
        single.fit(tmp_path, tmp_path / "request", tmp_path)
    with pytest.raises(ValueError, match="identity"):
        single.predict(None, None, None, None, {})
