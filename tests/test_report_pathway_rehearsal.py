"""Check archived pre-fit dispatch, stage accounting and public report provenance."""

import json
from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import report_pathway_rehearsal as report

CONFIG = Path("configs/pathway_construction_rehearsal_v2.json")


@pytest.mark.skipif(
    not (report.ARCHIVE / "t2-easy" / "training.json").exists(),
    reason="December 6 local archive unavailable",
)
def test_original_unfitted_candidates_blocked_at_live_gate(tmp_path, monkeypatch):
    """Use the production gate and the current public contract for every old model."""
    report.runner.plan_run(
        tmp_path, report.runner.PUBLIC, json.loads(CONFIG.read_text())
    )
    loader = report.runner.release.load_events

    def training_only(packet, split, contract):
        assert split == "train"
        return loader(packet, split, contract)

    monkeypatch.setattr(report.runner.release, "load_events", training_only)
    receipt = report.replay_archive(tmp_path, report.ARCHIVE, report.runner.PUBLIC)
    cases = receipt["cases"]
    assert (
        len(cases) == 6 and receipt["optimizer_calls"] == receipt["rollout_calls"] == 0
    )
    assert sum(row["stage"] == "base" for row in cases.values()) == 4
    for row in cases.values():
        assert row["failure"] and row["fit_requested"] is False
        assert not any(
            "meal_rate_g_per_min" in rhs for rhs in row["rhs_sources"].values()
        )
        assert any(
            path["status"] == "missing_required_path" and path["target"] == "Gp"
            for path in row["path_evidence"]
        )
    assert (
        report.replay_archive(tmp_path, report.ARCHIVE, report.runner.PUBLIC) == receipt
    )


def _study(root):
    plan = sealed_write(
        root / "plan.json",
        {
            "settings": {"max_fits_per_task": 12, "max_mean_nmse": 0.10},
        },
    )
    ids = {}
    tasks = {}
    for task in ("cstr-hard", "t2-easy"):
        primary = task == "cstr-hard"
        row = {
            "stage": "base",
            "fit_requested": primary,
            "prefit": {"status": "admitted" if primary else "missing_required_path"},
            "admission": {
                "eligible": primary,
                "reasons": [] if primary else ["no path"],
            },
        }
        training = sealed_write(
            root / task / "training.json",
            {
                "plan": plan["artifact_sha256"],
                "rows": {"candidate": row},
                "contract": {"targets": ["T"], "units": {"T": "K"}},
                "scales": {"T": 1.0},
                "fits_requested": 2 if primary else 0,
                "refits_requested": int(primary),
                "refits": {"candidate": {"structure": {"mechanisms": []}}}
                if primary
                else {},
                "shortlist": ["candidate"] if primary else [],
            },
        )
        ids[task] = training["artifact_sha256"]
        score = {
            "mean": 0.0,
            "by_target": {"T": 0.0},
            "events": {"val_001": {"mean": 0.0, "targets": {"T": {"nmse": 0.0}}}},
        }
        desc = {"equations": ["dT/dt = 1"], "initializations": ["T(0) = 2"]}
        dev = sealed_write(
            root / task / "development.json",
            {
                "training": ids[task],
                "primary": "candidate" if primary else None,
                "diagnostic": None,
                "scores": {"candidate": score} if primary else {},
                "descriptions": {"candidate": desc} if primary else {},
                "curves": {
                    "val_001": {
                        "time": [0, 1],
                        "observed": {"T": [2, 3]},
                        "predictions": {"candidate": {"T": [2, 3]}} if primary else {},
                    }
                },
            },
        )
        tasks[task] = {"development": dev["artifact_sha256"]}
    barrier = sealed_write(
        root / "rosters.json", {"plan": plan["artifact_sha256"], "tasks": ids}
    )
    sealed_write(
        root / "summary.json",
        {
            "rosters": barrier["artifact_sha256"],
            "tasks": tasks,
            "test_data_opened": False,
        },
    )
    sealed_write(
        root / "archived-replay.json",
        {
            "plan": plan["artifact_sha256"],
            "optimizer_calls": 0,
            "rollout_calls": 0,
            "cases": {
                f"archive-{i}": {
                    "stage": "base" if i < 4 else "revision",
                    "failure": "Missing meal path",
                    "additional_violations": [],
                    "path_evidence": [
                        {
                            "source": "meal",
                            "target": "Gp",
                            "status": "missing_required_path",
                        }
                    ],
                }
                for i in range(6)
            },
        },
    )


def test_report_embeds_validation_curves_counts_and_equations(tmp_path):
    _study(tmp_path)
    page = report.render(tmp_path).read_text()
    assert page.count("data:image/png;base64,") == 1
    assert "6 archived T2 nominations" in page
    assert "0 optimizer calls and 0 trajectory rollouts" in page
    assert "Abstained" in page and "dT/dt = 1" in page
    assert "Primary forecast · candidate" in page
    assert "Rejected pre-fit" in page
    assert "unresolved" in page


def test_report_refuses_edited_summary_or_inconsistent_fit_costs(tmp_path):
    _study(tmp_path)
    d = sealed_read(tmp_path / "t2-easy" / "training.json")
    d["fits_requested"] = 1
    with pytest.raises(ValueError, match="dispatches"):
        report._counts(d, {"primary": None, "scores": {}})
    summary = tmp_path / "summary.json"
    summary.write_text(summary.read_text().replace("false", "true"))
    with pytest.raises(ValueError, match="digest differs"):
        report.render(tmp_path)


def test_signed_rate_terms_distinguish_delayed_state_and_instantaneous_shifts():
    model = {
        "targets": ["I", "U", "Gp"],
        "memory": {"driver": "I", "name": "z", "receiver": "U"},
        "terms": {
            "Gp": [
                {
                    "kind": "level",
                    "channels": ["meal_rate_g_per_min"],
                    "coefficient": -2,
                },
                {
                    "kind": "increment",
                    "channels": ["meal_rate_g_per_min"],
                    "coefficient": 5,
                },
            ],
            "U": [
                {"kind": "level", "channels": ["z"], "coefficient": -0.1},
                {"kind": "contrast", "channels": ["E", "Uii"], "coefficient": 0.02},
            ],
        },
    }
    html = report._t2_signs({"models": {"m": model}}, "m")
    assert "-0.02" in html and "negative fitted meal coefficient" in html
    assert "insulin-driven memory lowers" in html
    model["terms"]["U"].append(
        {"kind": "square", "channels": ["Uii"], "coefficient": 1}
    )
    assert report._linear_rate_gain(model, "Uii", "U") is None
