"""The formal input is an alternative to reading prose, independent of task names."""

import json
from hashlib import sha256

import pytest

from autoformalism.research import (
    common_balance,
    discovery_checks,
    formal_contract,
    formal_task,
    prose_reader,
)
from scripts.automatic_graphs import contract as projection
from scripts.formal_tasks import neutral, prepare
from scripts.graph_release import release
from scripts.phase_c_run import evidence
from tests.test_graph_release_contrasts import _events

COMMON = {
    "interpolation": "piecewise_linear",
    "target_access": "initial_only",
    "supplied_histories": "inputs_and_auxiliaries",
    "parameters": "shared",
    "observation_error": "unspecified",
}


def channels(y="y", u="u"):
    return [
        {"name": y, "unit": "", "role": "targets"},
        {"name": u, "unit": "", "role": "external_inputs", "use": "required"},
    ]


def case(kind="memory", **change):
    return (
        COMMON
        | {
            "initialization": "common_hidden_preparation",
            "channels": channels(),
            "mechanisms": [{"source": "u", "target": "y", "kind": kind}],
        }
        | change
    )


@pytest.mark.parametrize("y,u", [("y", "u"), ("current", "field")])
def test_no_prose_or_benchmark_lookup(y, u, monkeypatch):
    def never(*args):
        raise AssertionError("Unexpected prose interpretation")

    monkeypatch.setattr(prose_reader.common_prompt, "interpret", never)
    monkeypatch.setattr(projection, "read", never)
    rows = _events()
    for r in rows:
        r["targets"][y] = r["targets"].pop("y")
        r["inputs"][u] = r["inputs"].pop("u")
    task = formal_task.Task.model_validate(
        case(
            channels=channels(y, u),
            mechanisms=[{"source": u, "target": y, "kind": "memory"}],
        )
    )
    text = task.encode("0" * 64)
    reading = prose_reader.incumbent(text, rows)
    assert reading == prose_reader.incumbent(task.encode("d" * 64), rows)
    assert reading[0] == "formal"
    assert reading[1]["required_paths"][0]["kind"] == "delayed_path"
    assert projection.screen(text, rows)["contract"] is None
    proof = evidence.constraints(text, rows)
    assert [[u, y, "memory"]] in proof["contract"]["required"]
    assert proof["probability"] == "no_declared_likelihood"


@pytest.mark.parametrize(
    "mechanism",
    [
        {"kind": "persistent_nonlinear_feedback", "source": "u", "target": "y"},
        {"kind": "transport_source_exchange", "target": "y", "roles": None},
    ],
)
def test_unbound_roles_keep_public_requirements(mechanism):
    task = formal_task.Task.model_validate(case(mechanisms=[mechanism]))
    t = task.encode("a" * 64)
    assert prose_reader.incumbent(t, _events()) is None
    q = projection.screen(t, _events())["contract"]
    assert q["drivers"] == ["u"] and q["target"] == "y"
    assert q["family"] == ("balance" if "roles" in mechanism else "feedback")
    assert [["u", "y", "path"]] in evidence.public(t, _events())["required"]


def test_bound_roles_use_declared_bindings_without_matching_words():
    cols = channels() + [channels(u=k)[1] for k in ["beta", "gamma"]]
    roles = {
        "transport": "u",
        "source_driver": "gamma",
        "exchange_driver": "beta",
        "source_auxiliary": None,
        "exchange_auxiliary": None,
    }
    req = {"kind": "transport_source_exchange", "roles": roles, "target": "y"}
    task = formal_task.Task.model_validate(case(channels=cols, mechanisms=[req]))
    c = formal_contract.construction(task)
    assert c["thermal"]["reaction"] == "gamma"
    assert all(
        discovery_checks._thermal_routes(c, {"y": ["u", "beta", "gamma"]}).values()
    )
    assert not all(discovery_checks._thermal_routes(c, {"y": ["u", "beta"]}).values())
    roles["exchange_driver"] = "u"
    with pytest.raises(ValueError):
        formal_task.Task.model_validate(case(channels=cols, mechanisms=[req]))


def test_generic_driver_not_bound_to_regulator_or_specific_target():
    cols = [
        *channels(),
        channels(y="R")[0],
        channels(y="F")[0],
        channels(u="w")[1],
        {"role": "auxiliaries", "name": "offset", "unit": ""},
    ]
    mech = {
        "kind": "delayed_removal",
        "source": "R",
        "stock": "y",
        "baseline": "offset",
        "measured_rate": "F",
    }
    task = formal_task.Task.model_validate(
        case(
            channels=cols,
            mechanisms=[{"kind": "path", "source": "u", "target": "y"}, mech],
            initialization="shared_causal_initialization",
        )
    )
    rows = _events()
    for e in rows:
        for k in ("R", "F"):
            e["targets"][k] = e["targets"]["y"]
        e["inputs"]["w"] = e["inputs"]["u"]
        e["auxiliaries"]["offset"] = e["inputs"]["u"]
    audit = evidence.public(task.encode("1" * 64), rows)
    assert [["w", k, "path"] for k in ("F", "R", "y")] in audit["required"]
    assert [["w", "R", "path"]] not in audit["required"]
    assert [["R", "F", "delayed_path"]] in audit["required"]
    assert "offset" not in str(audit["required"])
    assert any(
        p["source"] == "offset"
        for p in formal_contract.construction(task)["required_paths"]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"target_access": "future"},
        {"observation_error": "guess"},
        {"initialization": "per_event"},
        {"known_solution": "du/dt"},
        {"channels": [*channels(), channels()[0]]},
        {"channels": channels(u="v")},
        {"channels": [channels()[0], channels()[1] | {"use": "excluded"}]},
        {"mechanisms": [{"kind": "path", "target": "u", "source": "y"}]},
        {"mechanisms": [{"kind": "path", "target": "y", "source": "foreign"}]},
        {"mechanisms": [{"kind": "arbitrary", "source": "u", "target": "y"}]},
        {
            "mechanisms": [
                {"kind": "persistent_nonlinear_feedback", "source": "u", "target": "y"}
            ],
            "channels": [channels()[0] | {"domain": "positive"}, channels()[1]],
        },
    ],
)
def test_invalid_specs_do_not_fall_through(change):
    with pytest.raises(ValueError):
        formal_task.Task.model_validate(case(**change))


def test_wrong_packet_and_duplicate_keys_cannot_reach_search():
    t = formal_task.Task.model_validate(case()).encode("2" * 64)
    for bad in [
        t.replace("/1", "/9", 1),
        t.replace('{"channels"', '{"channels":[],"channels"'),
        t + " ",
        " " + t,
    ]:
        for reader in (projection.screen, prose_reader.incumbent, evidence.public):
            with pytest.raises(ValueError):
                reader(bad, _events())
    for r in [{"trajectory_id": "test_0"}, {"inputs": {"bad": []}}]:
        with pytest.raises(ValueError):
            formal_task.decode(t, [_events()[0] | r])


def test_readings_have_structural_content_and_rename_invariance():
    docs = prepare.catalog(prepare.CATALOG)
    assert len(docs) == 18
    for task, _, _ in docs.values():
        obj = task.model_dump()
        mapping = {v.name: "s" + str(i) for i, v in enumerate(task.channels)}
        for c in obj["channels"]:
            c["name"] = mapping[c["name"]]

        def rename(v, mapping=mapping):
            if isinstance(v, dict):
                return {k: rename(x) if k != "kind" else x for k, x in v.items()}
            if isinstance(v, list):
                return [rename(x) for x in v]
            return mapping.get(v, v)

        obj["mechanisms"] = [rename(r) for r in obj["mechanisms"]]
        fresh = formal_task.Task.model_validate(obj)
        a, b = map(formal_contract.obligations, [task, fresh])
        assert [mapping[k] for k in a["required_inputs"]] == b["required_inputs"]
        assert set(map(mapping.get, a["excluded_sources"])) == set(
            b["excluded_sources"]
        )
        assert [rename(p) for p in a["required_paths"]] == b["required_paths"]
        assert fresh.unassigned == task.unassigned
        if not fresh.unassigned:
            c = formal_contract.construction(fresh)
            assert c["mode"] == formal_contract.construction(task)["mode"]
            if c["mode"] == "isolated":
                assert set(b["excluded_sources"]) > set(fresh.inputs("excluded"))
        else:
            assert (
                formal_contract.projection(task)["contract"]["family"]
                == formal_contract.projection(fresh)["contract"]["family"]
            )


def test_prepare_is_isolated_and_resumable(tmp_path):
    public, root, config = (
        tmp_path / "public",
        tmp_path / "out",
        tmp_path / "config.json",
    )
    path = public / "not_a_known_case"
    path.mkdir(parents=True)
    t = "Read y driven by u with memory.\n"
    (path / "proposer_prompt.txt").write_text(t)
    (path / "train.json").write_text(json.dumps({"name": "train", "rows": _events()}))
    item = {k: v for k, v in case().items() if k not in COMMON}
    item.update(
        sources=[sha256(t.encode()).hexdigest()],
        citations={k: [1] for k in prepare.CITES},
        review="Causal effect",
    )
    config.write_text(json.dumps({"version": 1, "policy": COMMON, "readings": [item]}))
    r = prepare.prepare(root, public, config)
    assert r == prepare.prepare(root, public, config)
    output = root / "compiled" / path.name
    assert release.packet(output)[1] == _events()
    alias = tmp_path / "renamed"
    copy = neutral.blind(root, alias)
    assert copy == neutral.blind(root, alias)
    ((key, pair),) = copy["pairs"].items()
    assert pair["public"] != pair["previous"]
    new, rows = release.packet(alias / "compiled" / key)
    assert list(rows[0]["targets"]) == [pair["names"]["y"]]
    assert formal_task.decode(new, rows).mechanisms[0].source == pair["names"]["u"]
    (output / "proposer_prompt.txt").write_text("changed")
    with pytest.raises(ValueError, match="duplicate"):
        prepare.prepare(root, public, config)
    (path / "proposer_prompt.txt").write_text(t + "Changed.")
    with pytest.raises(ValueError, match="Unreviewed"):
        prepare.prepare(root, public, config)
    (path / "other.json").write_text("unexpected")
    with pytest.raises(ValueError, match="isolated"):
        prepare.prepare(root, public, config)


@pytest.mark.parametrize("context", [[], ["limit"], ["alpha", "beta"]])
def test_two_storage_roles_need_no_specific_reporting_signal(context):
    from autoformalism.research.trajectory_function_fitting import _rows

    aux = ["A", "B", "L", "M", "initial", *context]
    cols = [
        channels()[0] | {"domain": "nonnegative"},
        channels()[1],
        channels(u="p")[1],
        *({"name": k, "unit": "", "role": "fixed_covariates"} for k in aux),
    ]
    rule = {
        "kind": "threshold_storage",
        "target": "y",
        "local": {"area": "A", "threshold": "L", "inflow": "u"},
        "upstream": {
            "area": "B",
            "threshold": "M",
            "inflow": "p",
            "initial": "initial",
        },
        "context": context,
    }
    task = formal_task.Task.model_validate(
        case(channels=cols, mechanisms=[rule], initialization="observed_initial")
    )
    c = formal_contract.construction(task)
    events = _events()
    for row in events:
        row["covariates"] = dict.fromkeys(aux, 1.0)
        row["inputs"]["p"] = row["inputs"]["u"]
    source, sink = common_balance._stores(c, _rows(events, "train")[0])
    assert source.initial == "initial" and sink.level == "y"
    assert c["balance"]["context"] == context


def test_alias_changes_only_identifiers_even_when_they_match_a_keyword():
    task = formal_task.Task.model_validate(
        case(
            channels=channels("path", "memory"),
            mechanisms=[{"source": "memory", "target": "path", "kind": "path"}],
        )
    )
    renamed, _ = neutral.substitute(task, [], {"path": "s1", "memory": "s0"})
    rule = renamed.mechanisms[0]
    assert (rule.source, rule.target, rule.kind) == ("s0", "s1", "path")
    with pytest.raises(ValueError, match="bijection"):
        neutral.substitute(task, [], {"path": "s0", "memory": "s0"})


def test_rotating_symbol_roles_preserves_compiled_permissions_and_paths():
    """Use the original vocabulary in deliberately different scientific roles."""

    def project(task, mapping):
        fields = {
            "external_inputs": "inputs",
            "auxiliaries": "auxiliaries",
            "fixed_covariates": "covariates",
            "targets": "targets",
        }
        row = {
            f: {k: 1.0 if f == "covariates" else [1.0, 1.0] for k in task.names(role)}
            for role, f in fields.items()
        }
        row["time"] = [0.0, 1.0]
        info = prepare._check(
            task, task.encode("7" * 64), [row | {"trajectory_id": "train_0"}]
        )

        def fact(values):
            x, y, kind = values
            return mapping[x], mapping[y], kind

        rule = info["graph"]
        return (
            info["interface"],
            {mapping[y]: domain for y, domain in task.domains.items()},
            {
                mapping[y]: {mapping[x] for x in group}
                for y, group in info["permitted"].items()
            },
            {frozenset(map(fact, q)) for q in rule["required"]},
            set(map(fact, rule["excluded"])),
        )

    for task, _, _ in prepare.catalog(prepare.CATALOG).values():
        names = sorted(c.name for c in task.channels)
        expected = project(task, {k: k for k in names})
        for i in range(1, len(names)):
            rotation = dict(zip(names, names[i:] + names[:i], strict=True))
            alternate, _ = neutral.substitute(task, [], rotation)
            assert project(alternate, {v: k for k, v in rotation.items()}) == expected
