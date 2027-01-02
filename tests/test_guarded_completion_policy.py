"""A separate numerical pass must be optional, protected and reproducible."""

from copy import deepcopy

import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import selector
from scripts.graph_release import locks
from scripts.guarded_completion import certificate, policy
from scripts.robust_transfer import backup, menu
from tests.test_graph_completion_numeric import artificial


def control():
    problem, _, point = artificial(repeated=True)
    base = locks.plain(
        {
            "mode": "combined",
            "selected": point,
            "primary": backup.name(point),
            "supported": menu.supported(problem, point),
            "alternatives": [],
        }
    )
    return problem, base


def test_untouched_and_undisclosed(tmp_path):
    problem, base = control()
    record = {"winners": {"crossfit": None}}

    def check(current):
        return policy.compare(
            problem,
            tmp_path,
            record,
            "before",
            base,
            current,
            tmp_path,
            tmp_path,
            "guard",
        )

    same, info = check(base)
    assert same is base and info["work"]["slots"] == 0 and not info["new_certificate"]
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="Undisclosed"):
        check(base | {"supported": not base["supported"]})


def test_from_scratch_through_local_certification_and_cache(tmp_path):
    problem, base = control()
    src = tmp_path / "initial"
    out = tmp_path / "pass"
    prior, history = selector.compare(
        problem, base, src, tmp_path / "old", p.digest("completion")
    )
    before = prior[policy.PRIOR]
    untouched = deepcopy((base, before, history))
    assert history["winners"][policy.PRIOR]

    def run(meta, verify):
        return policy.compare(
            problem,
            src,
            meta,
            p.digest("completion"),
            base,
            before,
            out,
            tmp_path / "cache",
            p.digest("guarded"),
            verify=verify,
        )

    chosen, result = run(history, False)
    assert (base, before, history) == untouched
    assert run(history, True) == (chosen, result)
    assert result["work"]["slots"] <= 16
    assert result["work"]["calls"] <= 108 * result["work"]["slots"]
    assert result["action"] in {"qualified", "already_verified"}
    assert certificate.assess(problem.data, chosen["selected"])["verified"]
    if result["new_certificate"]:
        assert chosen["selected"]["source"] in result["eligible"]
        assert chosen["selected"]["admissible"]
        assert backup.protects(before["selected"], chosen["selected"])
    with pytest.raises(ValueError, match="completion"):
        run(history | {"registration": "f" * 64, "incumbent": "x"}, True)
