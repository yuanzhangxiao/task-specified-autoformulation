"""The path explorer is read-only and escapes all data embedded in the page."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.show_revision_paths import render


def test_escaped_record_and_no_new_analysis(tmp_path):
    label = "x/fold-0"
    row = sealed_write(
        tmp_path / label / "paths.json",
        {
            "summary": "s",
            "current_history": {"branches": []},
            "revision_graph": None,
            "current_graph": None,
            "omitted_training": {"events": {}},
            "revision_vs_control": None,
            "reason": "</script>",
            "optional_study": {"status": "unchanged_abstain"},
        },
    )
    sealed_write(
        tmp_path / "index.json",
        {
            "protocol": "describe-revision-paths-1",
            "post_selection_only": True,
            "causal_attribution": False,
            "summary": "s",
            "labels": {label: row["artifact_sha256"]},
        },
    )
    text = render(tmp_path).read_text()
    assert text.count("</script>") == 1
    assert render(tmp_path).read_text() == text
    (tmp_path / label / "paths.json").write_text("{}")
    with pytest.raises(ValueError):
        render(tmp_path)
