"""Check the fresh pooled experiment and its boundaries."""

import json

import numpy as np
import pytest

from scripts import prepare_lifespan_proposals as study


def test_paired_public_lifespan_prompts(tmp_path):
    table = tmp_path / "ages.tsv"
    rows = "".join(f"{i}\t{100 + i}\t100000\tprivate\n" for i in range(1, 19))
    table.write_text("age\tcases\tpy\tnote\n" + rows)
    root = tmp_path / "batch"
    first = study.prepare(table, root)
    assert first == study.prepare(table, root)
    plan = study.api.worker.load_manifest(root)
    assert first["requests"] == len(plan["requests"]) == 24
    for i in range(12):
        a, b = (plan["requests"][f"{arm}{i:02}"] for arm in "pe")
        assert a["seed"] == b["seed"] == 100 + i
        msg = a["messages"][-1]["content"]
        assert msg.replace(study.prior.HINT + " ", "") == b["messages"][-1]["content"]
        assert "0-4 101 " in msg and "85+ 118 " in msg
    assert all(
        x not in json.dumps(plan)
        for x in ["private", "P108", "collaborator", "Israel", "Canada", "linear-power"]
    )
    table.write_text(table.read_text().replace("118", "119"))
    with pytest.raises(ValueError, match="Different batch"):
        study.prepare(table, root)


def test_incomplete_input_refused():
    with pytest.raises(ValueError):
        study.packets(study.Bands(np.ones(17), np.ones(17), 0))
