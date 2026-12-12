"""Public language supplies endpoints. The fitter receives no reviewed profile."""

import json
from pathlib import Path

import pytest

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.mechanism_functional import Rule
from autoformalism.research import freeze_contract
from autoformalism.research.pathway_freeze_candidates import _brief
from autoformalism.research.prompt_only_contract import parse_contract

PUBLIC = Path("artifacts/phase-c-development-final-v2/public")
PACKET = PUBLIC / "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"


def _public():
    raw = read_seal(PACKET / "specification.json")
    return (PACKET / "proposer_prompt.txt").read_text(), {
        k: raw[k] for k in ("targets", "external_inputs", "auxiliaries")
    }


def _routes(contract):
    return [(r["source"], r["target"], r["kind"]) for r in contract["required_paths"]]


def test_public_input_use_is_distinct_from_the_explicit_mechanisms(monkeypatch):
    prompt, roles = _public()

    def reject(*args, **kwargs):
        pytest.fail("The parser consulted a profile or opened an additional file")

    monkeypatch.setattr(Path, "open", reject)
    monkeypatch.setattr(freeze_contract, "_domain", reject)
    monkeypatch.setattr(freeze_contract, "load_contract", reject)
    contract = parse_contract(prompt, roles)
    assert _routes(contract) == [
        ("meal_rate_g_per_min", "Gp", "path"),
        ("I", "U", "delayed_path"),
        ("Uii", "U", "path"),
    ]
    assert contract["required_inputs"] == [
        "meal_rate_g_per_min",
        "insulin_pmol_per_kg_min",
    ]
    assert contract["input_evidence"] in prompt
    assert contract["target_domains"] == dict.fromkeys(roles["targets"], "nonnegative")
    assert "Explicit" in contract["domain_evidence"]["Gp"]
    assert "Assume" in contract["domain_evidence"]["I"]
    assert "Assume" in contract["domain_evidence"]["U"]
    assert json.loads(json.dumps(contract)) == contract
    _, brief = _brief(contract)
    (assigned,) = [r for r in brief.requirements if r.requires_dynamic_memory]
    assert assigned.id == "path_2"
    for rule in contract["directions"]:
        decoded = Rule.model_validate({k: v for k, v in rule.items() if k != "source"})
        assert decoded.public_requirement in prompt
        assert decoded.sign_basis in contract["assumptions"]


def test_external_and_target_relabeling_with_changed_scientific_descriptions():
    prompt, roles = _public()
    names = {
        n: f"q{i}" for i, n in enumerate(n for values in roles.values() for n in values)
    }
    names["meal_rate_g_per_min"] = "supply_rate"
    for name, new in names.items():
        prompt = prompt.replace(f"{name}(t)", f"{new}(t)")
    prompt = (
        prompt.replace("meal", "supply")
        .replace("insulin", "regulator")
        .replace("glucose", "cargo")
    )
    renamed = {k: [names[n] for n in values] for k, values in roles.items()}
    result = parse_contract(prompt, renamed)
    assert _routes(result) == [
        ("supply_rate", names["Gp"], "path"),
        (names["I"], names["U"], "delayed_path"),
        (names["Uii"], names["U"], "path"),
    ]
    assert result["required_inputs"] == renamed["external_inputs"]
    prompt = prompt.replace(
        "supply timing and supply amount contribute",
        f"{names['insulin_pmol_per_kg_min']}(t) contributes",
    )
    assert (
        _routes(parse_contract(prompt, renamed))[0][0]
        == names["insulin_pmol_per_kg_min"]
    )


@pytest.mark.parametrize(
    ("old", "new", "failure"),
    [
        ("meal timing", "unknown timing", "pathway"),
        ("regulates", "might affect", "pathway"),
        ("delayed insulin-action", "delayed inhibitory", "sign"),
        ("Use these supplied inputs", "Optionally use these inputs", "input use"),
        ("primary nonnegative target", "signed target", "domain"),
        ("supplied insulin-independent contribution", "a component", "contribution"),
        (
            "to glucose utilization [unit: mg",
            "to glucose utilization [unit: g",
            "units",
        ),
        (
            "renal excretion rate",
            "supplied insulin-independent contribution to glucose utilization",
            "contribution",
        ),
        ("observed tissue glucose mass", "insulin concentration", "pathway"),
    ],
)
def test_unresolved_or_conflicting_language_abstains(old, new, failure):
    prompt, roles = _public()
    assert old in prompt
    with pytest.raises(ValueError, match=failure):
        parse_contract(prompt.replace(old, new), roles)


def test_role_exchange_or_substituted_coverage_is_rejected():
    prompt, roles = _public()
    with pytest.raises(ValueError, match="role"):
        parse_contract(prompt, roles | {"directions": []})
    roles["targets"][0], roles["external_inputs"][0] = (
        roles["external_inputs"][0],
        roles["targets"][0],
    )
    with pytest.raises(ValueError, match="roles"):
        parse_contract(prompt, roles)
