"""A citation is mandatory and a bound actor must be a state."""

from dataclasses import asdict

import pytest

from scripts.flow_verifier.language import Claim, compile_text

READING = {"L5": "The input affects the response via the auxiliary."}
CLAIM = Claim("route_via", "u", "p", "a")


def program(*items, **extra):
    return compile_text(
        READING,
        {
            "L5": {
                "quote": READING["L5"],
                "claims": list(items),
                "remaining": [],
                "size": "none",
                "explanation": "connect the same participant",
            }
            | extra
        },
        ("u",),
        ("p", "a"),
    )


def test_role_binding_and_gaps():
    q = asdict(CLAIM)
    p = program(q)
    assert p.covered and p.binding == (("L5", CLAIM),)
    assert not program(q, remaining=["Identity unknown"]).covered
    assert not program(remaining=["Whole statement"]).covered
    assert not program(q | {"role": "optional"}).covered
    with pytest.raises(ValueError):
        compile_text(READING, {}, (), ())
    with pytest.raises(ValueError):
        program()
    with pytest.raises(ValueError):
        program(q, q)
    with pytest.raises(ValueError):
        program(q, q | {"role": "forbidden", "actor": "internal"})
    with pytest.raises(ValueError):
        program(q, q | {"role": "forbidden"})


@pytest.mark.parametrize(
    "edit",
    [{"actor": v} for v in ("u", "p", "none", "other", "z3")]
    + [
        {"target": "u"},
        {"kind": "anything"},
        {"role": "not_forbidden"},
        {"kind": "common_loss"},
        {"kind": "weakening"},
        {"skip": True},
        {"role": None},
        {"source": ["u"]},
    ],
)
def test_refuse_broken_bindings(edit):
    with pytest.raises(ValueError):
        program(asdict(CLAIM) | edit)


@pytest.mark.parametrize(
    "edit", [{"quote": "wrong"}, {"remaining": [" "]}, {"size": "diagnostic"}]
)
def test_reject_bad_attestation(edit):
    with pytest.raises(ValueError):
        program(asdict(CLAIM), **edit)


def test_incompatible_modality_by_implication():
    q = asdict(CLAIM)
    with pytest.raises(ValueError):
        program(q, asdict(Claim("path", "u", "p", "none", "forbidden")))
    with pytest.raises(ValueError):
        program(q | {"kind": "gain_via"}, q | {"role": "forbidden"})
    assert program(q, q | {"kind": "gain_via", "role": "optional"}).covered
