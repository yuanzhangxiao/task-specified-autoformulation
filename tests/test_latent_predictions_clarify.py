"""Conflict feedback must be truthful, minimal and independent of the answers."""

import itertools
import json

import pytest

from scripts.latent_hybrid import worker
from scripts.latent_predictions import clarify as v
from scripts.latent_predictions import clarify_worker, first, signatures


def test_conflicts_cover_the_entire_property_language():
    fields = tuple(first.VALUES)
    for values in itertools.product(*first.VALUES.values()):
        claimed = dict(zip(fields, values, strict=True))
        unsupported = v.conflicts(claimed)
        assert bool(unsupported) == (not signatures.compatible(claimed))
        for n in range(4):
            for subset in itertools.combinations(fields, n):
                part = {k: claimed[k] if k in subset else "unknown" for k in fields}
                assert bool(signatures.compatible(part)) == (
                    not any(set(msg) <= set(subset) for msg in unsupported)
                )
        for i, s in enumerate(unsupported):
            assert not any(
                set(t) <= set(s) for j, t in enumerate(unsupported) if j != i
            )


def test_ties_and_unsupported_values_cannot_be_silently_fixed():
    trial = {
        "onset": "flat_tangent",
        "doubling": "more_than_twice",
        "after": "declining",
    }
    assert v.conflicts(trial) == [["doubling"], ["onset", "after"]]
    assert set(v.closest(trial)) == set(signatures.OPERATORS)
    assert v.closest(trial | {"doubling": "twice"}) == ["serial", "single"]
    assert signatures.compatible(trial) == []
    with pytest.raises(ValueError):
        v.conflicts(trial | {"after": "fabricated"})


def examples():
    original = first.packet(
        {
            "background": "Unrelated prose",
            "driver": "intensity",
            "recipient": "pixel",
            "recipient_quantity": "rate",
            "coefficient_of_h": "negative",
        }
    )
    a = signatures.signature("single")
    b = signatures.signature("serial")
    pair = {"A": a, "B": b | {"after": "declining"}}
    return v.packet(original, pair)


def plan():
    record = examples()
    return {
        "model": "qwen",
        "revision": worker.MODELS["qwen"][1],
        "schema": v.schema(),
        "packets": {worker.digest(record): record},
    }


def test_only_field_names_are_supplied_in_the_comparison():
    req = plan()
    (_, c), (_, f) = clarify_worker.batch(worker, req)
    assert c.pop("messages")[0] == f["messages"][0]
    row = next(iter(req["packets"].values()))
    base, plus = [json.loads(row[arm][1]["content"]) for arm in clarify_worker.ARMS]
    assert base.pop("unsupported_subsets") is None
    assert plus.pop("unsupported_subsets") == {"A": [], "B": [["onset", "after"]]}
    assert base == plus and "Unrelated prose" not in json.dumps(base)
    f.pop("messages")
    assert c == f
    with pytest.raises(ValueError):
        list(clarify_worker.batch(worker, req | {"revision": "changed"}))


def test_tamper_and_unsupported_replies(tmp_path):
    req = plan()
    v.stage(tmp_path, req)
    assert b"python3 clarify_worker.py " in (tmp_path / "run.sh").read_bytes()
    with pytest.raises(ValueError):
        v.stage(tmp_path, req | {"revision": "changed"})
    answer = {
        "A": signatures.signature("single"),
        "B": signatures.signature("serial"),
        "basis": "Two stages.",
    }
    rec = {"status": "responded", "finish": "stop", "content": json.dumps(answer)}
    assert v.parse(rec)["status"] == "valid"
    assert v.parse(rec | {"finish": "length"}) == {"status": "truncated"}
    for problem in [
        answer | {"name": "new"},
        answer | {"A": answer["A"] | {"after": 3}},
    ]:
        assert v.parse(rec | {"content": json.dumps(problem)}) == {"status": "invalid"}
    assert v.parse(rec | {"content": '{"basis":"other",' + rec["content"][1:]}) == {
        "status": "invalid"
    }
    with pytest.raises(ValueError):
        v.parse({"status": "reserved"})


def paired_fixture():
    from scripts.latent_predictions import review_choice as rc
    from scripts.latent_predictions import review_score
    from tests.test_latent_predictions_evaluation import proposal_fixture

    source, _ = proposal_fixture()
    rows = source["prompts"]["packet"]
    refs = {}
    replies = {}
    for i, row in enumerate(rows):
        ref = str(i)
        refs[ref] = [["packet", row["mode"], row["seed"]]]
        updated = {
            side: {k: row["pair"][side][k] for k in first.VALUES} for side in "AB"
        }
        good = {"status": "valid", "pair": updated, "basis": "Separated responses."}
        empty = {"status": "truncated"}
        bad = {
            "status": "valid",
            "pair": updated | {"A": updated["A"] | {"onset": "jump"}},
        }
        replies[ref] = {
            "review": good if i < 2 else empty,
            "feedback": good if i % 2 == 0 else bad,
        }
    matched = rc.match(source["prompts"], refs, replies)
    data = {
        "mapping": source["mapping"],
        "prompts": matched,
        "results": source["results"],
    }
    return data | {"counts": review_score.aggregate(data)}


def test_different_denominators_and_changed_predictions():
    from scripts.latent_predictions import review_score

    book = paired_fixture()
    counts = book["counts"]["frozen"]
    assert counts["paired"] == {"both": 1, "review": 1, "feedback": 1, "neither": 1}
    assert counts["edits"]["feedback"] == {"changed": 2}
    assert counts["items"]["review"]["missing"] == 2
    assert counts["minimum"]["route_pairs"] == 2
    assert counts["submitted"]["status"] == {"distinct": 4}
    assert counts["review"]["status"] == {"distinct": 2, "truncated": 2}
    assert counts["review"]["route_pairs"] == 1
    assert counts["feedback"]["route_pairs"] == 2
    assert counts["feedback"]["val"] == {"constant_input": 2}
    flat = review_score.cases(book["prompts"], "review")
    assert flat["packet"][2]["pair"] == {}
    assert flat["packet"][3]["prior"]["A"]["name"] == "single"
    with pytest.raises(ValueError):
        review_score.cases(book["prompts"], "pick-the-best")


def test_incomplete_reviews_or_modified_names_are_rejected():
    from scripts.latent_predictions import review_choice as rc

    row = paired_fixture()["prompts"]["packet"][0]
    with pytest.raises(ValueError, match="Cannot change"):
        rc.assess(row["pair"], {"status": "valid", "pair": row["pair"]})
    with pytest.raises(ValueError, match="counterpart"):
        rc.match({}, {}, {"q": {}})
    with pytest.raises(ValueError, match="review arm"):
        rc.match({}, {"q": []}, {"q": {}})
    early = dict(row, status="valid")
    with pytest.raises(ValueError, match="Unreviewed"):
        rc.match({"k": [early]}, {}, {})
    chk = {"A": signatures.signature("single"), "B": signatures.signature("serial")}
    revised = rc.assess(
        chk, {"status": "valid", "pair": chk | {"B": chk["B"] | {"after": "unknown"}}}
    )
    assert revised["changes"] == {"B.after": ["withdrawn", "rising", "unknown"]}
    assert revised["check"]["status"] == "distinct"


def test_sealed_choice_cannot_depend_on_the_validation_split():
    from scripts.latent_predictions import composition
    from scripts.latent_predictions import review_choice as rc
    from tests.test_latent_predictions_evaluation import synthetic

    task, public, route, models, _, _ = synthetic(3, -1, "shutter")
    models[composition.FAMILY] = models["serial"]
    src = paired_fixture()
    args = (
        {"j": route},
        {"tasks": {"c": task}},
        public,
        {"j": models},
        {"mapping": src["mapping"], "choices": {"j": {}}},
        src["prompts"],
    )
    result = rc.choose(*args)
    assert len(result["j"]) == 2
    tag = next(iter(result["j"]))
    args[4]["choices"]["j"][tag] = {"issue": "changed"}
    with pytest.raises(ValueError, match="Different measurement"):
        rc.choose(*args)
    public["split"] = "val"
    with pytest.raises(ValueError, match="Inconsistent public packet"):
        rc.choose(*args)


def test_joint_comparison_keeps_identical_denominators_and_original_names():
    from scripts.latent_predictions import publish
    from tests.test_latent_predictions_evaluation import illustration, proposal_fixture

    base, _ = proposal_fixture()
    data, curves = illustration()
    update = paired_fixture() | {"refs": {"example": True}}
    joined = publish.with_reviews(base, update)
    rows = list(publish.proposed(joined, data))
    assert len(rows) == 4 + 3 * 4
    assert len({(r["mode"], r["seed"], r.get("initial_mode")) for r in rows}) == len(
        rows
    )
    assert len(base["prompts"]["packet"]) == 4
    assert joined["counts"]["frozen"]["review"]["status"]["truncated"] == 2
    page = publish.html(data | {"early": joined}, curves)
    assert "hClarifyCounts" in page and "<img src=x>" not in page
    update["prompts"]["packet"][0]["pair"]["A"]["name"] = "changed"
    with pytest.raises(ValueError, match="Different prior"):
        publish.with_reviews(base, update)


def test_sparse_review_keeps_controls_without_counting_them_as_llm_requests():
    from scripts.latent_predictions import review_score

    book = paired_fixture()
    base = book["results"]["j"]
    packet = book["prompts"]["packet"]
    proposed = {
        row[mode]["check"]["tag"]
        for row in packet
        for mode in ("review", "feedback", "minimum", "submitted")
        if "tag" in row[mode]["check"]
    }
    subset = base | {"pairs": {k: base["pairs"][k] for k in proposed}}
    assert proposed < base["pairs"].keys()
    restored = review_score.reuse_controls(subset, base)
    assert restored == base
    counts = review_score.aggregate(book | {"results": {"j": restored}})
    assert counts["frozen"]["feedback"]["route_pairs"] == 2
    assert counts == book["counts"]
    with pytest.raises(ValueError, match="different scores"):
        review_score.reuse_controls(base | {"pairs": {"serial|single": {}}}, base)
