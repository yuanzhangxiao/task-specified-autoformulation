"""Embed scientific text safely and preserve the independent review denominators."""

import json

import pytest

from scripts.mechanism_scope import report


def test_quoted_grammar_cannot_close_the_data_block():
    sample = {"q": "foo & </script><script>alert(99)</script>"}
    page = report.render(sample)
    assert "<script>alert(99)" not in page and "/*READER*/" not in page
    body = page.split('<script type="application/json" id="data">')[1].split(
        "</script>", 1
    )[0]
    assert json.loads(body) == sample


def test_no_alias_of_reader_results_by_dict_order():
    def lang(v):
        return {
            "language": {
                "blind": {
                    "rows": [
                        {
                            "id": "a",
                            "statement": "b",
                            "reference": "c",
                            "pair": 1,
                            "read": v,
                            "why": "w",
                            "probe": {
                                "kind": "opposition",
                                "source": "u1",
                                "target": "y1",
                            },
                        }
                    ]
                }
            }
        }

    d = {
        "clauses": {k: {"rows": []} for k in ("claims", "grid")},
        "readers": {"direct": lang("second"), "paired": lang("first")},
    }
    (row,) = report.text_rows(d)
    assert row["direct"] == "second" and row["two_questions"] == "first"
    d["readers"]["direct"]["language"]["blind"]["rows"][0]["id"] = "z"
    with pytest.raises(ValueError, match="mismatch"):
        list(report.text_rows(d))
