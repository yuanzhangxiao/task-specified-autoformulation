"""Grid certification, retention, original-equation replay and split boundaries."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_local_rate_selection as selection
from scripts import run_local_endpoint_rates as run
from tests.test_run_witness_nonlinear import _history


def test_infeasible_certificate_skips_every_fraction_and_replays(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An excluded candidate was fitted")

    proof = {"status": "certified_infeasible", "upper_fraction": None}
    monkeypatch.setattr(run.ceiling, "_cell", lambda *args: proof)
    monkeypatch.setattr(run.ep, "fit_cell", forbidden)
    fields = (
        tmp_path,
        "roster",
        0,
        [-1.0, 1.0],
        0,
        {"inputs": ["x", "x"]},
        None,
        [],
        {0.0: [], 1.0: [{}]},
        [],
        "y",
    )
    location, fits = run._one_rate((*fields, False))
    assert (location["cells"], location["skipped"], fits) == (2, 2, {})
    monkeypatch.setattr(run.ceiling, "_cell", forbidden)
    assert run._one_rate((*fields, True)) == (location, fits)
    (tmp_path / "certificates/000.json").unlink()
    with pytest.raises(ValueError, match="Missing local rate receipt"):
        run._one_rate((*fields, True))


def test_local_training_split_retains_incumbents_and_replays_every_live_fit(
    tmp_path, monkeypatch
):
    public, quiet, baseline = _history(tmp_path, reversal=True)
    history, source, fractions, reference, out = [
        tmp_path / k for k in ("history", "paths", "fractions", "endpoints", "new")
    ]
    run.paths.previous.experiment(history, public, quiet, baseline)
    run.paths.experiment(source, public, history)
    run.prior.experiment(fractions, public, history, source)
    old = run.old.experiment(reference, public, history, source, fractions)
    run.ceiling.experiment(reference / "even/linear-ceiling", public, history, source)
    choose = run.refine.nominate_grid

    def short_grid(rows):
        # Keep one inherited rate, one new point. Exercise actual proofs and fits.
        observed = choose(rows)
        if observed is None:
            row = next(
                i for i in rows if i["result"]["status"] != "certified_infeasible"
            )
            rates, index, term = row["rates"], row["rate_index"], row["term_index"]
        else:
            rates, index, term = (
                observed[k] for k in ("anchor_rates", "anchor_index", "term_index")
            )
        return {
            "pairs": [rates, [rates[0], rates[1] * 1.02]],
            "term_index": term,
            "old_pair_indices": {"0": index},
        }

    monkeypatch.setattr(run.refine, "nominate_grid", short_grid)
    fit = run.ep.fit_cell
    called = []

    def checked_fit(p, *args, **kwargs):
        assert set(p.events) == {f"train_{i:03}" for i in range(0, 16, 2)}
        called.append(args[:2])
        return fit(p, *args, **kwargs)

    load_rows = run.paths.prior.fixed.pilot.load_rows

    def training_only(folder, split):
        assert split == "train"
        return load_rows(folder, split)

    monkeypatch.setattr(run.ep, "fit_cell", checked_fit)
    monkeypatch.setattr(run.paths.prior.fixed.pilot, "load_rows", training_only)
    args = (out, public, history, source, reference)
    result = run.experiment(*args)
    even = result["groups"]["even"]
    assert len(called) == even["fit_count"] == even["cells"] - even["skipped"] > 0
    assert even["matched_fit_count"] > 0
    assert result["groups"]["odd"]["cells"] == 0
    mark = sealed_read(out / "choice.json")
    for k, fold in result["folds"].items():
        chosen = mark["folds"][k]
        assert fold["baseline"] == old["folds"][k]["constrained"]
        assert set(fold["baseline"]["eligible_revisions"]) <= set(
            fold["expanded"]["eligible_revisions"]
        )
        for arm in ("baseline", "expanded", "scalar"):
            assert "confirmation_nmse" not in chosen[arm]
            assert chosen[arm]["selected_model"] == fold[arm]["selected_model"]
        panels = list(map(set, fold["events"].values()))
        assert sorted(map(len, panels)) == [4, 4, 8]
        assert len(set.union(*panels)) == 16

    audit = selection.audit(public, out)
    assert audit["choice"] == mark["artifact_sha256"]
    for key, fold in audit["folds"].items():
        if fold["n"]:
            chosen = result["folds"][key]["expanded"]["eligible_revisions"]
            assert fold["counts"]["promoted"] == sum(
                k.startswith("local/") for k in chosen
            )
            assert set(fold["panels"]) == {"fitting", "selection"}
    assert selection.audit(public, out) == audit

    def no_fit(*args, **kwargs):
        pytest.fail("Replay tried to solve or certify a new candidate")

    monkeypatch.setattr(run.ep, "fit_cell", no_fit)
    monkeypatch.setattr(run.ceiling, "_cell", no_fit)
    assert run.experiment(*args, replay=True) == result
    p = next((out / "even/fits").rglob("*.json"))
    receipt = sealed_read(p)
    p.unlink()
    with pytest.raises(ValueError, match="Missing local rate receipt"):
        run.experiment(*args, replay=True)
    sealed_write(p, {"upstream": "unrelated", "result": receipt["result"]})
    with pytest.raises(ValueError, match="Upstream identity changed"):
        run.experiment(*args, replay=True)
