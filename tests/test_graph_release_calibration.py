"""Check actual controls and deterministic experiment restart."""

from scripts.graph_release import calibration


def test_noisy_controls_preserve_evaluation_denominators(tmp_path):
    results = calibration.run(tmp_path, 16)
    assert results == calibration.run(tmp_path, 16)
    for case, item in results["results"].items():
        assert item["budget"]["max_tv"] <= 0.010000001
        assert item["menu"]["false_exclusion"]["n"] == (0 if case == "omitted" else 16)
        assert (
            item["cuts"]["incorrect_text_challenged"]["n"]
            + item["cuts"]["correct_text_challenged"]["n"]
            == 16
        )
        assert item["menu"]["family_inadequate"]["count"] == 0
    for p in results["power"]:
        if p["rank"] == 0:
            assert p["analytic"] == p["lower"]
