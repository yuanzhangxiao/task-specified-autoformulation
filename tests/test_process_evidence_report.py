"""Report construction never changes a choice or hides a nonpassing forecast."""

import io
import json
import zipfile

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import figure, records, report


def system():
    return {
        "trials": {
            "m": {
                "conditions": {"conditional": "consistent"},
                "review": {"verdict": "represented"},
                "label": "blind",
                "grades": [
                    {
                        "citation": "L5",
                        "kind": "adaptation",
                        "source": "u",
                        "target": "y",
                        "status": "unresolved",
                        "quote": "text",
                    }
                ],
            }
        },
        "validation": [1, 2],
        "events": [{"event": "a", "per_output": {"p": 0.2, "x": 0.3}}],
        "table": {
            "combined/primary": {
                "key": "m",
                "loss": 0.01,
                "validation": 0.2,
                "grade": "unresolved",
                "supported": False,
                "fallbacks": 0,
                "solver_count": 2,
                "solver_max": 0.01,
            },
            "combined/reference": {
                "key": "m",
                "loss": 0.01,
                "validation": 0.2,
                "grade": "unresolved",
                "supported": False,
                "fallbacks": 0,
                "solver_count": 2,
                "solver_max": 0.01,
            },
        },
        "status": {"combined": {"strict": {"supported": False}}},
        "work": {
            "extend": {"attempts": 12, "calls": 77, "eligible": 7},
            "refit": {"attempts": 12, "calls": 80, "eligible": 10},
        },
        "nominated": {
            "counts": {"emitted": 10, "accepted": 6, "duplicate": 3, "invalid": 1}
        },
        "system": "trial",
        "targets": ["p", "x"],
        "survey": [{"original": "unclear", "critique": "allowed", "expected": False}],
    }


def test_scientific_labels_and_all_attempts_are_separate():
    s = system()
    out = records.comparison([s], "combined")
    assert out["validation"] == 0.2 and out["events"] == 2 and out["replicated"] == 2
    assert out["support"] == 0 and out["review"]["represented"] == 1
    assert out["conditional"] == {"consistent": 1}
    assert out["with_alternative"] == 0
    assert records.accounting([s])["fit"]["combined"]["eligible"] == 7
    s["work"]["extend"]["attempts"] = 8
    with pytest.raises(ValueError, match="budgets"):
        records.accounting([s])
    s = system()
    s["nominated"]["counts"]["emitted"] += 1
    with pytest.raises(ValueError, match="proposal"):
        records.accounting([s])
    s["nominated"]["counts"]["excluded"] = 1
    assert records.accounting([s])["nominations"]["excluded"] == 1
    with pytest.raises(ValueError, match="empty"):
        records.comparison([], "combined")


def test_check_every_label_and_count_unknown_separately():
    rows = [
        {
            "panel": panel,
            "index": i,
            "record": {"quote": "example"},
            "expected": True,
            "original": "required",
            "critique": "unclear",
        }
        for panel in ("controls", "fresh")
        for i in range(12)
    ]
    info = records.evidence([system()], {"controls": rows})
    assert info["panels"]["fresh"]["critique"]["unclear_positive"] == 12
    assert info["panels"]["real"]["original"]["unclear_negative"] == 1
    assert info["panels"]["real"]["critique"]["tn"] == 1
    for bad in [rows[:-1], [*rows, rows[0]]]:
        with pytest.raises(ValueError, match="Unpaired"):
            records.evidence([system()], {"controls": bad})


def test_immutable_inputs_and_html_safe_offline_package(tmp_path):
    attack = "</script><script>alert(1)</script>"
    data = {"systems": [system()], "untrusted": attack, "test_statement": "énergie"}
    sha = report.publish(tmp_path, data)
    assert report.publish(tmp_path, data) == sha
    package = tmp_path / "process-evidence.zip"
    assert ids.sha(package) == sha
    page = tmp_path / "REPORT.html"
    doc = page.read_text()
    assert attack not in doc and "/*DATA*/" not in doc and "/*READER*/" not in doc
    assert "default-src 'none'" in doc
    assert "énergie" in doc
    assert (
        records.checked(
            tmp_path / "evidence.json", ids.sha(tmp_path / "evidence.json")
        )["untrusted"]
        == attack
    )
    with pytest.raises(ValueError, match="audit"):
        records.checked(tmp_path / "evidence.json", sha)
    with zipfile.ZipFile(io.BytesIO(package.read_bytes())) as z:
        assert z.testzip() is None
        for path in z.namelist():
            assert z.read(path) == (tmp_path / path).read_bytes()
        for row in z.read("SHA256SUMS").decode().splitlines():
            sig, name = row.split()
            assert ids.sha(tmp_path / name) == sig
        assert len(z.read("events.csv").splitlines()) == 3
        assert "validation" not in json.loads(z.read("evidence.json"))["systems"][0]
    with pytest.raises(ValueError):
        report.archive({"../no": b""})
    assert report.cell(" =CELL()").startswith("'")
    link = tmp_path / "link"
    link.symlink_to(page)
    with pytest.raises(ValueError):
        report.save(link, b"")


def test_disallow_inconsistent_stationary_comparison(tmp_path):
    plan = ids.write(
        tmp_path / "plan.json",
        {
            "method": {
                "free": "original",
                "public": "v1",
                "clean": True,
                "training_only": False,
            }
        },
    )
    book = ids.write(tmp_path / "summary.json", {"plan": plan[ids.DIGEST], "tasks": {}})
    cat = {"models": {}, "enrollment": "original", "original": {ids.DIGEST: "v1"}}
    with pytest.raises(ValueError, match="Wrong refit"):
        records.stationary_fit(None, cat, [], tmp_path, book[ids.DIGEST])


def test_figure_compares_scalar_curves_and_marks_all_events():
    def candidate(tag, loss):
        primary = "combined/primary"
        events = [
            {
                "name": str(i),
                "clock": [0, 1],
                "measurements": {"x": [1, 2]},
                "models": {"r": {"x": [1, 1]}, "a": {"x": [1, 2]}},
            }
            for i in range(4)
        ]
        return {
            "targets": ["x"],
            "system": tag,
            "validation": events,
            "table": {
                primary: {"validation": loss, "key": "a"},
                figure.CONTROL: {"validation": 1, "key": "r"},
            },
            "events": [
                {"policy": policy, "event": e["name"], "validation_nmse": v}
                for policy, v in [(primary, loss), (figure.CONTROL, 1)]
                for e in events
            ],
        }

    first, second = candidate("x", 0.02), candidate("y", 0.12)
    items = [system(), candidate("z", 0.4), second, first]
    assert figure.biggest(items) == [first, second]
    assert figure.short("validation_sine_p1p5") == "Sine period 1.5"
    assert figure.short("validation_ramp_r0p01") == "Ramp rate 0.01"
    assert figure.short("validation_wave_nu3") == "Wave frequency 3"
    assert figure.draw({"systems": items}).startswith(b"\x89PNG")
    first["validation"].pop()
    with pytest.raises(ValueError, match="four issued"):
        figure.draw({"systems": items})


def test_standalone_archive_verification(tmp_path):
    from scripts.process_evidence import verify_package as verify

    s = system()
    s["settings"] = {"sd": {"x": 1.0}}
    s["targets"] = ["x"]
    s["table"][figure.CONTROL] = s["table"][figure.PRIMARY].copy()
    model = s["trials"]["m"]
    model["loss"] = 0.0
    for item in s["table"].values():
        item["validation"] = 0.25
        item["loss"] = 0.0
    common = {"clock": [0, 1], "measurements": {"x": [1, 3]}}
    s["training"] = [common | {"name": "a", "models": {"m": {"x": [1, 3]}}}]
    s["validation"] = [common | {"name": "b", "models": {"m": {"x": [1, 2.5]}}}]
    s["events"] = [
        {
            "system": "trial",
            "event": "b",
            "policy": p,
            "model": "m",
            "served": "m",
            "slot": "d",
            "fallback": False,
            "per_output": {"x": 0.25},
            "validation_nmse": 0.25,
        }
        for p in s["table"]
    ]
    data = {
        "systems": [s],
        "score_count": 3,
        "policies": {"combined": records.comparison([s], "combined")},
    }
    sig = report.publish(tmp_path, data)
    z = tmp_path / "process-evidence.zip"
    assert verify.verify(z, sig)["validation_curves"] == 1
    with pytest.raises(ValueError, match="checksum"):
        verify.verify(z, "f" * 64)
    docs = report.files(data)
    docs["unknown"] = b""
    z.write_bytes(report.archive(docs))
    with pytest.raises(ValueError, match="archive contents"):
        verify.verify(z, ids.sha(z))
    docs.pop("unknown")
    docs["events.csv"] += b" "
    z.write_bytes(report.archive(docs))
    with pytest.raises(ValueError, match="manifest"):
        verify.verify(z, ids.sha(z))
    s["validation"][0]["models"]["m"]["x"][1] = 2.2
    sig = report.publish(tmp_path, data)
    with pytest.raises(ValueError, match="Score or scale"):
        verify.verify(z, sig)
    s["validation"][0]["models"]["m"]["x"][0] = 1.3
    sig = report.publish(tmp_path, data)
    with pytest.raises(ValueError, match="start"):
        verify.verify(z, sig)
    with pytest.raises(ValueError, match="Repeated"):
        verify.index(s["events"], "system")
