"""Synthetic controls for the two independent blood datasets."""

import json

import pandas as pd
import pytest

from scripts import deg_evidence as data


def visits():
    return pd.DataFrame(
        [
            [
                f"donor{i}",
                "TET2",
                c,
                "10",
                "10",
                "A",
                alt,
                age,
                n,
                100 - n,
                100,
                n / 100,
            ]
            for i in range(11)
            for c, alt in [("4", "G"), ("4", "C"), ("X", "T")]
            for age, n in [(82, 5), (78, 0)]
        ],
        columns=[*data.KEY, "Age", *data.COUNTS, "VAF"],
    ).astype(str)


def single_cells():
    return pd.DataFrame(
        {
            "Sample": ["d"] * 6,
            "Age": [82] * 6,
            "Sample_type": ["CH"] * 6,
            "Single_cell": [True] * 5 + [False],
            "PassedQC": [True] * 4 + [False, True],
            "Cluster": ["HSC/MPP"] * 3 + ["GMP", "HSC/MPP", "HSC/MPP"],
            "Genotype": ["WT-CH", "TET2-TET2", "Undetermined"] + ["DNMT3A"] * 3,
            "Cell": list(range(6)),
        }
    )


def test_donor_holdout_and_deterministic_visit_order():
    raw = visits()
    folds = data.blood(raw, {"TET2"}, {"donor10"}, set())
    assert [d.person_id.nunique() for d in folds.values()] == [6, 2, 2]
    union = pd.concat(folds.values())
    assert union.person_id.nunique() == 10
    assert union.clone_id.nunique() == 20
    assert data.token("donor10") not in set(union.person_id)
    assert union.age.tolist() == [78, 82] * 20
    assert union.vaf.tolist() == [0, 0.05] * 20
    # Applying the secondary exclusion cannot move other donors between sets.
    changed = data.blood(raw.iloc[::-1], {"TET2"}, {"donor10"}, {"donor0"})
    for name, frame in folds.items():
        kept = frame[frame.person_id != data.token("donor0")]
        pd.testing.assert_frame_equal(kept.reset_index(drop=True), changed[name])


@pytest.mark.parametrize(
    ("key", "value"),
    [("Age", "nan"), ("TOTALcount", "0"), ("VAF", "0.4"), ("MUTcount_Xadj", "0.2")],
)
def test_invalid_reads(key, value):
    frame = visits().iloc[:2].copy()
    frame.loc[0, key] = value
    with pytest.raises(ValueError, match="Invalid age or incompatible"):
        data.trajectories(frame)


def test_duplicate_measurement_and_singleton():
    with pytest.raises(ValueError, match="Repeated"):
        data.trajectories(visits().iloc[[0, 0]])
    with pytest.raises(ValueError, match="without longitudinal"):
        data.trajectories(visits().iloc[[0]])


def test_unknowns_excluded_and_bad_labels_rejected():
    table = single_cells()
    m = data.marrow(table).iloc[0]
    assert (m.wild, m.mutant, m.unknown, m.mutant_fraction) == (1, 1, 1, 0.5)
    table.loc[1, "Genotype"] = "unclassified"
    with pytest.raises(ValueError, match="genotype"):
        data.marrow(table)


def test_partial_checkpoint_recovery_and_hash_failure(tmp_path, monkeypatch):
    files = {}
    for name in data.FILES:
        path = tmp_path / name
        if name == "fabre.tsv":
            visits().to_csv(path, sep="\t", index=False)
        elif name == "jakobsen.tsv":
            single_cells().to_csv(path, sep="\t", index=False)
        else:
            path.write_text("TET2" if name == "genes.txt" else "donor10")
        files[name] = (0, data.digest(path.read_bytes()))
    monkeypatch.setattr(data, "FILES", files)
    data.run(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["blood_train"]["marker_series"] == 12
    assert set(summary) == {"blood_train", "marrow"}
    manifest = (tmp_path / "sha256.json").read_bytes()
    stamp = (tmp_path / "train.csv").stat().st_mtime_ns
    recovery = tmp_path / "validation.csv"
    recovery.write_text("incomplete")
    data.run(tmp_path)
    assert (tmp_path / "sha256.json").read_bytes() == manifest
    assert data.digest(recovery.read_bytes()) == json.loads(manifest)[recovery.name]
    assert (tmp_path / "train.csv").stat().st_mtime_ns == stamp
    (tmp_path / "fabre.tsv").write_text("bad")
    with pytest.raises(ValueError, match="checksum"):
        data.run(tmp_path)
