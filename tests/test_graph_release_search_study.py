"""Search study checks an independent forecast-flow oracle and cost bounds."""

from scripts.graph_release import search_study as study


def test_independent_oracle_and_budget(tmp_path, monkeypatch):
    monkeypatch.setitem(study.PROTOCOL, "small", 4)
    monkeypatch.setitem(study.PROTOCOL, "large", [3])
    item = study.run(tmp_path)
    assert item["infeasible"] > 0
    assert item["brute"]["subsets"] == 2 * 512 + 2048 + 8192
    assert item["brute"]["tested"] >= item["packed"]["tested"]
    for row in item["wide"]:
        assert row["methods"]["packed"]["upper"] == 3
    assert item == study.run(tmp_path)


def test_cost_certification_and_ties(monkeypatch):
    monkeypatch.setitem(study.PROTOCOL, "limit", 32)
    out = study.wide(8)
    assert out["methods"]["packed"]["upper"] == 8
    assert out["methods"]["packed"]["lower"] == 8
    assert out["methods"]["unpacked"]["status"] == "incomplete"
    ties = study.wide(8, True)
    assert ties["methods"]["packed"]["status"] == "incomplete"
    assert ties["methods"]["packed"]["lower"] == 8
