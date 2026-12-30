"""The offline report must preserve counts and display arbitrary service text safely."""

import json

import pytest

from scripts.protected_functions import report, review, statistics


@pytest.mark.parametrize("name", ["overview", "detail"])
def test_equations_and_untrusted_formulas_become_plain_data(name):
    nasty = '</script><script>bad()</script><img src="x">'
    page = report.page(name, {"probe": nasty}).decode()
    assert nasty not in page and "{{common." not in page and "{{CONTENT}}" not in page
    stored = page.split('<script id="data" type="application/json">')[1].split(
        "</script>"
    )[0]
    assert json.loads(stored)["probe"] == nasty
    assert "innerHTML" not in page and "fetch(" not in page
    assert set(report.LABELS) == {*statistics.SIMPLE, *statistics.HYBRID}


def test_distinguish_the_policy_and_the_selected_function():
    example = {
        "diagnostic": {
            "operations": ["sigmoid(T)"],
            "new_terms": {"terms": 4, "distinct": 2, "below_099": 1},
        },
        "screen": {"stage": "no_shared_rate_evidence"},
        "scope": "broader",
        "intervention": "missing_route",
        "witnesses": [{}],
        "trials": [{"source": "language", "admitted": True, "closest": 0.98}],
    }
    case = {
        "id": "unrelated",
        "diagnostics": {"s0": example},
        "fits": {"wide_llm.s0": {"proposed": True, "closest": 0.98}},
        "scores": {
            k + ".s0": {"nmse": v}
            for k, v in {
                "wide_llm": 0.2,
                "library": 0.5,
                "wide_library": 0.18,
                "routed": 0.09,
                "restart": 0.5,
            }.items()
        },
    }
    groups = review.cohorts([case])
    first = groups["broader"]
    assert first == groups["all"] == groups["routed"]
    assert first["kept_novel"] == 1 and groups["ordinary"]["admitted"] == 0
    assert first["vs_control"]["counts"] == {"loss": 1}
    assert first["kept_vs_library"]["counts"] == {"win": 1}
    costs = {
        k: {
            "starts": 1,
            "proposal_starts": 0,
            "proposal_admitted": 0,
            "proposed": 0,
            "novel_selected": 0,
        }
        for k in statistics.HYBRID
    }
    with pytest.raises(ValueError, match="counts"):
        report._crosscheck(costs, groups)
    costs["wide_llm"].update(
        proposal_starts=1, proposal_admitted=1, proposed=1, novel_selected=1
    )
    report._crosscheck(costs, groups)
    costs["routed"]["starts"] = 2
    with pytest.raises(ValueError, match="budget"):
        report._crosscheck(costs, groups)
