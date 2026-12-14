# Can the existing signals distinguish the dip from the renewed rise?

December 14, 2026 · Orion to Astra · [Earlier memory test](2026-12-14-orion-response-memory.md) · [Training comparison](../../output/orion-phase-separation-20261214/summary.json)

**Test a joint effect of existing insulin memory and current signals before adding another state.** The deterministic check issued this request for the 150 g meal in D-32, D-33 and D-35. These parents share the same training observations. The request identifies a plausible experiment. It does not establish which equation works.

## The measured shoulder

For single meals without administered insulin, find the largest fall before the main maximum, then compare the forecast over the same interval. Times below are minutes from ingestion onset. Each dose is represented once, using onset zero for display.

| Meal | First peak → dip → main peak | Observed dip change (pmol/L) | D-33 change (pmol/L) |
|---|---|---:|---:|
| 30 g | 35 → 42 → 111 | −0.32 | +5.73 |
| 60 g | 37 → 44 → 106 | −0.73 | +9.86 |
| 90 g | 38 → 46 → 101 | −1.52 | +15.79 |
| 150 g | 41 → 58 → 95 | −14.25 | +105.37 |

On the 150 g event the **current measured levels nearly repeat**. Yet their insulin slopes have opposite signs.

| Minute | Insulin | Plasma glucose | Tissue glucose | Insulin slope (pmol/L/min) | Reconstructed D-33 memory |
|---|---:|---:|---:|---:|---:|
| 52 | 463.34 | 384.84 | 216.09 | −1.03 to −0.63 | 0.326 |
| 65 | 466.01 | 387.53 | 214.74 | +1.45 to +3.32 | 0.459 |

All three measured coordinates differ by at most 0.0484 pooled standard deviations. The memory differs by 0.381 of its own standard deviation. Searching again over all eligible pairs with the memory included gives a closest separation of 0.350. Using freely simulated insulin, plasma glucose and memory together with supplied tissue glucose gives 0.430. Each search can select a different closest pair. No additional state was introduced.

## How the check works

On the retained 12 fitting rows, six meals qualify. Align by onset and compare through minute 180, the common horizon. Each panel uses one trace per dose. Verify the three observed 90 g versions agree over that horizon, then substitute each shift in turn. Forecasts can differ between shifts. The insulin infusion and its filter are both zero on these traces.

Keep slope directions only when central differences over ±1 and ±3 minutes and both one-sided three-minute estimates all agree and exceed 0.02 pmol/L/min in absolute value. The table reports the range across those four estimates. Compare centers at least 12 minutes apart within a meal. Repeat at seven minutes of separation and separately with a higher slope floor of 0.10. The 30 g dip is unresolved at that higher floor.

For each eligible dip versus renewed rise, minimize the largest absolute coordinate difference after dividing each signal by its panel-wide standard deviation. Reconstruct memory retrospectively by integrating its fitted affine law with piecewise-linear measured insulin from the prescribed start. A separate free rollout generates insulin, plasma glucose and memory using the unchanged parent. Reconstructed memory never enters forecasting.

The exploratory request requires the wrong predicted dip direction, measured separation ≤0.05 and both memory-inclusive separations >0.10 across all shifts and settings. The 150 g distances across the three parents and settings were 0.030–0.048 measured, 0.204–0.352 reconstructed and 0.249–0.431 freely simulated. These cutoffs are descriptive, without calibration against noise or prospective performance. Nearby states can legitimately have opposing slopes. Current measurements may still suffice for a steep function, and memory separation alone cannot guarantee a successful refit.

## Reproduce

Run `PYTHONPATH=src:. .venv/bin/python -m scripts.assess_phase_separation` from the project root with the earlier training receipts. In the sealed summary, use `models[name].feedback` for dose-level requests, `events` for changes in the fitted terms and `panels[].checks[].views` for matching witnesses. The CLI prints the broader dip-versus-any-rise comparison, which includes other doses. The table above uses `dip_vs_renewed_rise` within the same meal.

No omitted fitting rows, validation or test events were opened. No LLM was called or model selected.
