"""Small regression tests for the export and manuscript evidence checks."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from check_tables import check_row, score, sensor_panel, table
from package import (
    APPENDICES,
    FILES,
    MARK,
    ROOT,
    STEM,
    clean_tex,
    editions,
    emit,
    guard,
    refresh,
)


def test_clean_text_preserves_math_and_removes_old_passages() -> None:
    body = (
        "\\RevKey\n"
        r"One \Del{obsolete} \Add{set $\{f(x)^{2}\}$}."
        "\n\\RevNote{4}{Relocated {proof}}\n"
        "\\BeginNew\nNew argument.\n\\EndNew\n\\OldArchive\n"
    )
    assert clean_tex(body) == "One set $\\{f(x)^{2}\\}$.\nNew argument.\n"


@pytest.mark.parametrize("fragment", [r"\RevNote{1}", r"\Del{unclosed", r"\Add no"])
def test_review_markup_must_balance(fragment: str) -> None:
    with pytest.raises(ValueError):
        clean_tex(fragment)


def test_no_author_content_in_clean_manuscript() -> None:
    paths = [ROOT / "main.tex", *(ROOT / "sections").glob("*.tex")]
    source = "\n".join(clean_tex(p.read_text()) for p in paths)
    assert not MARK.search(source)
    assert r"\input{revision}" not in source
    assert "review/" not in source
    assert r"\label{thm:control}" in source
    assert "We assumed the task specification is always correct." not in source


def test_reject_wrong_archive_before_rendering(tmp_path: Path) -> None:
    packed = tmp_path / "sample.zip"
    emit(packed, {"a.tex": b"a", "b.bib": b"b"})
    with ZipFile(packed) as z:
        assert z.namelist() == ["a.tex", "b.bib"]
        assert z.read("b.bib") == b"b"
    digest = sha256(packed.read_bytes()).hexdigest()
    guard(packed, digest)
    packed.write_bytes(b"other")
    with pytest.raises(ValueError, match="Unrecognized archive"):
        guard(packed, digest)


@pytest.mark.parametrize(
    ("label", "keep", "expected"),
    [
        ("N", "CH", (0, 0, 1, 0)),
        ("N", "H", (0, 0, 1, 0)),
        ("C", "H", (1, 0, 1, 1)),
        ("H", "H", (1, 1, 0, 2)),
        ("H", "NCH", (0, 0, 0, 0)),
    ],
)
def test_wrong_exclusions_and_points_are_separate(
    label: str, keep: str, expected: tuple[int, int, int, int]
) -> None:
    assert score({"label": label, "keep": keep}) == expected


def test_detect_unknown_decision_and_changed_numerical_cell() -> None:
    with pytest.raises(ValueError, match="Unknown label"):
        score({"label": "H", "keep": "NC"})
    with pytest.raises(ValueError, match="expected"):
        check_row({"control": ["1"]}, "control", [2])


def test_new_sections_are_shared_for_every_edition(tmp_path: Path) -> None:
    editions(dict.fromkeys(FILES, b"template"), b"retired", tmp_path)
    with (
        ZipFile(tmp_path / f"{STEM}-source.zip") as author,
        ZipFile(tmp_path / f"{STEM}-clean-source.zip") as clean,
        ZipFile(tmp_path / f"{STEM}-appendices-source.zip") as extract,
    ):
        assert set(extract.namelist()) == set(FILES + APPENDICES)
        for name in APPENDICES:
            assert extract.read(name) == clean.read(name) == author.read(name)
        for root in (clean.read("main.tex"), extract.read("appendices.tex")):
            assert root.index(rb"\input{sections/formulation}") < root.index(
                rb"\input{sections/method}"
            )
        assert author.read("review/previous.pdf") == b"retired"
        assert "review/previous.pdf" not in clean.namelist()
        assert b"review/" not in extract.read("appendices.tex")


def test_refresh_rejects_modified_archive(tmp_path: Path) -> None:
    archive = tmp_path / "other.zip"
    emit(archive, {"unexpected.tex": b"ignored"})
    with pytest.raises(ValueError, match="Unrecognized archive"):
        refresh(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_revision_rows_need_both_keys() -> None:
    with pytest.raises(ValueError, match="repeats"):
        table("method", "discovery-revise")
    assert len(table("method", "discovery-revise", key_columns=2)) == 6


def test_empty_sensor_panel_cannot_validate_printed_results(tmp_path: Path) -> None:
    (tmp_path / "SUMMARY.csv").write_text("system,link_status\n")
    (tmp_path / "SUPPORT.csv").write_text("system,panel,grid\n")
    with pytest.raises(ValueError, match="Incomplete sensor panel"):
        sensor_panel(tmp_path)
