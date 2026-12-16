"""Check that pooling by age and the portable figure stay aligned."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import plot_incidence_note as note


@pytest.fixture
def study(tmp_path: Path) -> Path:
    for family, name, *_ in note.MODELS:
        folder = tmp_path / "frozen" / f"{family}-2"
        folder.mkdir(parents=True, exist_ok=True)
        for file, record in [
            ("locked", {"observed": list(range(18)), "predicted": list(range(18))}),
            ("split-rates", [20, 21]),
        ]:
            path = folder / f"{file}.json"
            rows = json.loads(path.read_text()) if path.exists() else {}
            path.write_text(json.dumps(rows | {name: record}))
    rates = tmp_path / "review/us/rates.csv"
    rates.parent.mkdir(parents=True)
    labels = ["<1", "1-4", *[f"{i}-{i + 4}" for i in range(5, 85, 5)], "85+"]
    rates.write_text(
        "age,incidence_per_100000\n"
        + "".join(f"{a},{i}\n" for i, a in enumerate(labels))
    )
    return tmp_path


def test_uses_the_correct_early_age_groups(study):
    europe, us, predictions = note.read_rates(study)
    assert len(europe) == 18 and len(us) == 19
    assert predictions[0, :4].tolist() == [20, 21, 0, 1]


def test_rejects_a_shifted_us_age_band(study):
    path = study / "review/us/rates.csv"
    path.write_text(path.read_text().replace("1-4,", "0-4,"))
    with pytest.raises(ValueError, match="US age groups"):
        note.read_rates(study)


def test_shareable_note_has_the_image_next_to_it(study):
    pytest.importorskip("matplotlib")
    note.build(study)
    with ZipFile(study / "collaborator/incidence-note.zip") as archive:
        assert f"]({note.FIGURE})" in archive.read(note.NOTE).decode()
        assert archive.read(note.FIGURE).startswith(b"\x89PNG")
