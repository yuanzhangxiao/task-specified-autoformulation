from scripts.physical_evidence import controls, refinement


def test_only_undecided_points_are_integrated_again():
    assert refinement.open_counts({}) == []
    info = {
        "outside_interval": [3, 5],
        "outside": {"goal": 0.9},
        "integration": {
            "3": {"lower": 0.898, "upper": 0.901},
            "4": {"lower": 0.883, "upper": 0.891},
            "5": {"lower": 0.907, "upper": 0.91},
        },
    }
    assert refinement.open_counts(info) == [3]
    info["outside_interval"] = [5, 5]
    assert refinement.open_counts(info) == []


def test_batches_use_separate_fixed_rng_streams_and_same_decision():
    x, _, _, panel, prior, rule = controls.geometry()
    args = (panel, prior, x, rule, 0.045)
    a = refinement._integrate(*args, [25, 39], 2049)
    assert 0 < a < 2049
    assert refinement._integrate(*args, [25, 39], 2049) == a
    assert refinement._integrate(*args, [25, 40], 2049) != a
