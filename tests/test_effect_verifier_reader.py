"""Each public request is cached before any expensive inference."""

import json

import pytest

from scripts.effect_verifier import language, reader
from tests.test_effect_verifier_language import NAMES, TEXT


def test_no_task_ids_or_answer_keys_in_job(tmp_path):
    row = {
        "arm": "main",
        "key": "ABCD_SECRET",
        "line": "L10",
        "aliases": NAMES,
        "statement": TEXT,
    }
    pin, jobs, links = reader.stage(tmp_path, [row, row | {"arm": "control"}])
    assert len(jobs) == 1 and len(links) == len(language.SEEDS)
    assert "ABCD_SECRET" not in json.dumps(jobs) and "L10" not in json.dumps(jobs)
    assert len(next(iter(links.values()))) == 2
    assert reader.stage(tmp_path, [row, row | {"arm": "control"}])[0] == pin
    with pytest.raises(ValueError):
        reader.stage(tmp_path, [row | {"grade": "ok"}])
    with pytest.raises(ValueError):
        reader.stage(tmp_path, [row, row])
    with pytest.raises(ValueError):
        reader.stage(tmp_path, [row | {"statement": TEXT + " Changed."}])
