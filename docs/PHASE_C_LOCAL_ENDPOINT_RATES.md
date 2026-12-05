# Refining the rates of a small model from training evidence

Eight fits of the same small CSTR-hard equation recovered **6.25%** of the observed intervention-dependent reversal and preserved the earlier fitting successes. The previous best was **0.281%**. The larger menu produced the same forecast choices on both selection panels. [Observed and predicted trajectories, model equations and rate grid](../output/local-endpoint-rates-20261205/cstr-hard/REPORT.html) · [Previous search](PHASE_C_ENDPOINT_CONSTRAINED_FITTING.md)

## Decision rule

1. On the fitting events, take the previously tested term and rate pair with the largest certified positive upper bound on recovery. Resolve ties using the saved term and rate indices. An unresolved bound supplies no ranking or exclusion. If there is no candidate with a quantified positive bound, retain the earlier menu.
2. Keep that term in the same two equations. Around its starting rates, sample multipliers \(2^{i/4}\) for \(i\in\{-4,-2,-1,0,1,2,4\}\), within the old ranges. For zero feedback, subdivide towards the nearest nonzero neighbors. Also examine three log-spaced decay values between the anchor and the next larger, previously tested decay at the same feedback. Remove duplicate rates. The maximum is 70 pairs.
3. For each pair, tabulate how the whole trajectory depends on the remaining shared coefficients. Calculate an upper bound on the fraction of the observed reversal consistent with the previously protected endpoint, late-change, turn and quiet-event constraints. Skip a requested fraction if a verified bound rules it out. Apply the earlier whole-contrast NMSE bound to the remaining requests. An inconclusive calculation leaves a request eligible for fitting.
4. Fit every remaining request and replay the original ODE on each fitting event. To advance, a fit must reproduce the signs at both measured extrema, meet the original NMSE limit of 0.10 and preserve the earlier passing shape checks. Preserve all previously available candidates and the scalar parent.
5. Use the original selection rule on four separate training events. Record and seal the chosen model before scoring the four confirmation events. Repeat with those two panels exchanged. Compare model identities and confirmation NMSE to the previous menu and scalar parent. When the other eight-event fitting panel supplies no reversal, use its previous fallback.

The rule is automatic once a candidate family and initial rate grid exist. The rate multipliers, grid size and 18 requested fractions are experiment settings. Only bounds for the individual tested rate pairs are certified. Selection and confirmation are repeated uses of the sixteen training interventions. Official validation and test events are reserved.

## What the reversal measures

The contrast \(Y(t)\) is a weighted sum of the temperatures in four fitting events. Their supplied input histories, initial-temperature contributions and every affine response cancel under the weights. The measured contrast reaches **+1.35078 K at 25.7** and **−0.33292 K at 27.0**. A model recovers a fraction \(f\) if its forecast reaches at least that fraction of both magnitudes with their respective signs. This feature is one aspect of the response to the different interventions. NMSE also measures the individual trajectories at every sampled time.

The nomination selected the centered square of jacket-feed temperature, \((T_{jf}-330)^2\), entering both the temperature and memory equations. Temperature feedback started at −1.21428 and memory decay at 0.85660. The previous upper bound was 22.56% at that pair. The local grid contains seven feedback values between −2.42856 and −0.60714 and ten decays between 0.42830 and 3.8663.

## Fitting and forecast results

| Quantity | Result |
|---|---:|
| Feature/rate pairs × requested reversal fractions | 70 × 18 |
| Skipped before fitting by verified linear bounds | 460 of 1,260 |
| Fits run | 800 |
| Fits with verified forecasts | 744 |
| Numerically unresolved fits | 56 |
| Fits reproducing both signs and meeting every required fitting check | 170 across 15 rate pairs |
| Previously tested fits reproduced at the inherited pair | 14 of 14 attempted there |

At one of the eight rate pairs that achieved 6.25%, the fitted model predicted **+0.14921 K** and **−0.02081 K** at the measured extrema. Its fitting NMSE was **0.01363**. At the same rate pair, asking for 12.5% increased fitting NMSE to **0.01626**. Its only lost shape was the temperature range on event 008. The measured range was 11.956 K, and the upper tolerance was 14.348 K. The forecast range grew from 13.893 K to **14.836 K**. Across the 38 verified 12.5% fits within the NMSE limit, 33 exceeded that event's range tolerance, and three lost only that check. At 25%, one verified fit reached the requested reversal and lost five earlier checks. These are outcomes at the constrained least-squares solutions returned by the current fitter. Other coefficients at the same rates could satisfy more checks.

Twelve rate pairs were certified infeasible under the linear constraints. Every other pair had a certified upper bound on recovery. The highest was **36.34%**. Thus a 50% target was out of reach at every tested pair even after relaxing the NMSE and remaining nonlinear shape checks. Finer or more distant rate choices and other forcing terms remain open. The certificates apply to the tabulated response columns. Pre-fit exclusions count saved fits. No wall-time speedup was measured.

| Active fitting panel | Previous menu confirmation NMSE | Expanded menu confirmation NMSE | Scalar confirmation NMSE |
|---|---:|---:|---:|
| Original selection events | 0.00409 | 0.00409 (scalar) | 0.00409 |
| Selection and confirmation exchanged | 0.02810 | 0.02810 (earlier cross-product model) | 0.01731 |

All 170 fitting-qualified fits were available for selection. None qualified on either selection panel. On the other fitting panel the rule prescribed no local search. Its first rotation kept the earlier memory model (0.12057) and its other rotation abstained. [Sealed selections](../output/local-endpoint-rates-20261205/cstr-hard/choice.json) · [Scores and fitted equations](../output/local-endpoint-rates-20261205/cstr-hard/summary.json)

**Why the 170 failed selection.** Every one passed the selection NMSE limit on both panels. On the original panel all lost the previously passing range and turn-magnitude checks on event 005 and late-change checks on 005 and 013. On the swapped panel all lost range and turn magnitude on event 007. The lowest new mean NMSE on the two panels was 0.03259 and 0.00661, compared with 0.01731 and 0.00409 for their scalar parents. On event 007 the measured temperature peaked at 372.42 K at time 11.9. The representative 6.25% revision peaked at 374.61 K at 10.3, while the scalar forecast peaked at 373.16 K at 11.9. [Per-model selection checks](../output/local-endpoint-rates-20261205/cstr-hard/selection-audit.json)

Events 005 and 007 vary feed temperature with jacket-feed temperature fixed at 330 K, so the new squared jacket term is identically zero on both. Changing its gain alone cannot repair their temperature curves. Refitting the shared coefficients and rates also changed the model's response to feed temperature. There is already a related warning in the fitting events: 008 varies feed temperature with the jacket again fixed at 330 K, and many fits overpredict its range. This distinguishes the whole-model consequence of refitting from the direct effect of the new forcing term.

## Can the equation fit the whole difference?

As a separate diagnostic, give the model the easier task of fitting *only* the 301-point temperature difference \(Y(t)\). At fixed rates the affine contributions cancel, leaving two response columns: the immediate and delayed effects of the selected input term. Fit their two shared gains directly by ordinary least squares, relaxing all the individual-event requirements. A zero forecast for the difference gives RMSE 0.86133 K. The lowest achievable RMSE among the 70 tabulated rate pairs under this relaxation was **0.17187 K**. Yet that least-squares solution predicted **+0.332 K** where the measured difference was **−0.333 K** at time 27. Agreement over much of the waveform can coexist with a wrong sign at its trough. This calculation used fitting events alone and had no role in selecting rates or forecasts.

## Next decision

Keep the scalar forecast on the original split. Make one bounded test of whether the family can reproduce more of the reversal while preserving the range on feed-only interventions. The consistent overprediction on the fitting events supplies the reason for this test. For any earlier passing range with upper tolerance \(R_e\), introduce one auxiliary scalar \(L_e\) during optimization and require \(L_e\le\hat T_e(t_i)\le L_e+R_e\) at every fitting sample. Such an \(L_e\) exists exactly when the forecast range is at most \(R_e\). With the two rates fixed, these are linear inequalities; the auxiliary scalar is an optimization variable and adds no state to the ODE. Replay the original checks for the lower range and the turns. Compare on the same event splits. If passing fits still fail to transfer, retain the simpler model and let the search consider another equation family. This finite grid leaves unsampled rate choices open.

## Reproduce

Run in Bash from the project root with the [previous fitting receipts](PHASE_C_ENDPOINT_CONSTRAINED_FITTING.md#reproduce) available.

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
result=output/local-endpoint-rates-20261205/cstr-hard
source_models=output/witness-memory-paths-20261205/cstr-hard
args=(--public "$packet" --root "$result" --history output/witness-nonlinear-training-v1/cstr-hard
      --source "$source_models"
      --reference output/protected-endpoint-search-20261205/cstr-hard)
.venv/bin/python -m scripts.run_local_endpoint_rates "${args[@]}" --workers 4
.venv/bin/python -m scripts.run_local_endpoint_rates "${args[@]}" --replay
.venv/bin/python -m scripts.audit_local_rate_selection --public "$packet" --root "$result"
.venv/bin/python -m scripts.render_local_endpoint_rates --public "$packet" --root "$result"
~~~

To reproduce the separate waveform diagnostic for the fitting panel with the measured reversal:

~~~bash
.venv/bin/python - "$packet" "$result" "$source_models" <<'PY'
from pathlib import Path
import sys
import numpy as np
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_local_endpoint_rates as run

packet, result, source = map(Path, sys.argv[1:])
group = sealed_read(source / "even/fitting.json")["group"]
summary = sealed_read(result / "summary.json")
grid = summary["groups"]["even"]["grid"]
data = run.paths.prior.fixed.pilot.load_rows(packet, "train")
rows = [data[key] for key in group["events"]]
term = group["nomination"]["nominated"][grid["term_index"]]
for witness in group["witnesses"]:
    c = run.paths.capacity.prepare_contrast(rows, summary["target"], witness)
    signal = run.prior.rates_audit._polynomial(c, term, witness)
    scores = []
    for feedback, decay in grid["pairs"]:
        x = run.paths.solver.response_columns(c.time, signal, feedback, decay)
        predicted = x @ np.linalg.lstsq(x, c.observed, rcond=None)[0]
        rmse = float(np.sqrt(np.mean((predicted - c.observed) ** 2)))
        scores.append((rmse, feedback, decay, predicted[c.extrema[0]]))
    print("zero RMSE", np.sqrt(np.mean(c.observed**2)))
    print("best RMSE, feedback, decay, predicted trough-time value", min(scores))
PY
~~~

[Rate nomination](../src/autoformalism/research/witness_rate_refinement.py) · [Checkpointed search and selection](../scripts/run_local_endpoint_rates.py)
