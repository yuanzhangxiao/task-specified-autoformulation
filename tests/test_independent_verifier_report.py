"""Offline review must preserve equations, escape user text and travel intact."""

import hashlib
import json
import zipfile

import pytest

from scripts.independent_verifier import report


def test_inert_evidence_is_lossless_and_smoke_is_opt_in():
    data = {"line": "λ & y < 3 </script><img onerror=x>@@STYLE@@ @@CODE@@"}
    page = report.render(data)
    raw = page.split('id="studyData">', 1)[1].split("</script>", 1)[0]
    assert "<" not in raw and "&" not in raw
    assert json.loads(raw) == data
    assert "PASS offline inspection" not in page
    assert "PASS offline inspection" in report.render(data, smoke=True)
    assert "https://" not in page and "http://" not in page
    assert "default-src 'none'" in page
    with pytest.raises(ValueError):
        report.safe_data({"loss": float("nan")})


def test_only_selected_evidence_is_packed_and_checksummed(tmp_path, monkeypatch):
    root = tmp_path / "result"
    reader = tmp_path / "reader"
    monkeypatch.setattr(report, "READINGS", ("spec.json",))
    for name in [
        "REPORT.html",
        "summary.json",
        "catalog.json",
        "controls.json",
        "measurement/results.json",
        "measurement/extent.json",
        "measurement/plan.json",
        "measurement/fits.csv",
        "tables/summary.csv",
        "other.txt",
    ]:
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    reader.mkdir()
    (reader / "spec.json").write_text("{}")
    summary = {"tables": {"summary": {}}}
    digest = report.package(root, reader, summary)
    assert digest == report.package(root, reader, summary)
    with zipfile.ZipFile(root / "independent-verifier.zip") as z:
        assert "other.txt" not in z.namelist()
        assert z.read("readings/spec.json") == b"{}"
        assert z.read("tables/summary.csv") == b"tables/summary.csv"
        assert z.read("assay.json") == b"controls.json"
        assert z.read("measurement/fits.csv") == b"measurement/fits.csv"
        assert z.testzip() is None
        lines = z.read("SHA256SUMS.txt").decode().splitlines()
        assert len(lines) == len(z.namelist()) - 1
        for line in lines:
            sha, name = line.split("  ")
            assert sha == hashlib.sha256(z.read(name)).hexdigest()

    monkeypatch.setattr(report, "READINGS", ("link.json",))
    (reader / "link.json").symlink_to(reader / "spec.json")
    with pytest.raises(ValueError, match="Linked result"):
        report.package(root, reader, summary)
    assert report.ids.sha(root / "independent-verifier.zip") == digest


def test_measurement_view_preserves_sparse_indices_and_retains_unplottable_pairs(
    tmp_path, monkeypatch
):
    folder = tmp_path / "measurement"
    folder.mkdir()
    plan = report.ids.write(folder / "plan.json", {"protocol": "control"})
    entry = {
        "packet": "p",
        "source": "u3",
        "target": "y9",
        "choice": "k",
        "sigma": 0.5,
        "status": "provisional",
        "old_pairs": 0,
        "eligible": {
            "k": {
                "simulated_directions": [0, -1],
                "other_open": ["opposition"],
                "contrary": 0,
            }
        },
        "observations": [
            {"prefix": [0], "held": [1], "compatible": True, "established": 0},
            {"prefix": [0, 3], "held": [6, 9], "compatible": True, "established": -1},
        ],
    }
    result = report.ids.write(
        folder / "results.json",
        {"ticket": plan[report.ids.DIGEST], "q": 3.5, "tasks": [entry]},
    )
    monkeypatch.setattr(report, "MEASUREMENT", result[report.ids.DIGEST])
    extent = report.ids.write(
        folder / "extent.json",
        {
            "basis": report.MEASUREMENT,
            "values": [
                {
                    "observed": [
                        {
                            k: {"lower": 0.3, "upper": 0.7}
                            for k in ("absolute", "controlled")
                        }
                    ],
                    "simulations": {"k": [{"absolute": 0.2, "controlled": 0.7}]},
                }
            ],
        },
    )
    monkeypatch.setattr(report, "EXTENT", extent[report.ids.DIGEST])
    view = report.measured(tmp_path, {"p": {"name": "synthetic"}})["cases"][0]
    assert (view["pairs"], view["established"]) == (2, 1)
    assert view["responses"]["k"] == [-1]
    assert (folder / "fits.csv").read_text().splitlines()[-1].endswith(",0,1,0")
    (p,) = view["observations"]
    assert (p["base"], p["first"], p["last"]) == (3, 6, 9)
    (folder / "plan.json").write_text("{}")
    with pytest.raises(ValueError):
        report.measured(tmp_path, {"p": {"name": "synthetic"}})


def test_opposite_direction_requires_an_actual_opposite_witness():
    obs = [{"established": d} for d in (1, 1, -1, 0, 1)]
    sim = {"simulated_directions": [0, -1, -1, -1, 0], "contrary": 3}
    assert report.return_counts(obs, sim) == {
        "no_clear_simulated_return": 2,
        "opposite_direction": 1,
    }
    with pytest.raises(ValueError, match="qualitative misses"):
        report.return_counts(obs, sim | {"contrary": 1})
