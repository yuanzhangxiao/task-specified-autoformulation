# Which temperature-equation edits help across interventions?

The scalar parent remains the selected CSTR-hard model. Two new one-coefficient edits produced 11 fitting-qualified forecasts from 36 joint fits. Three improved both temperature range and whole-event RMSE over their rate-matched unedited memory models on both separate feed-temperature interventions. All 11 were less accurate than the scalar parent on each of those interventions, and both selection panels retained the scalar. [Forecast plots, equations and per-event errors](../output/intervention-edit-search-20261206/cstr-hard/REPORT.html)

## Using fitting interventions to rank edits

The [previous experiment](PHASE_C_ISOLATED_INPUT_REVISION.md) selected a squared feed-temperature term after inspecting four fitting events where the incumbent lost to the scalar and its squared jacket-temperature term was inactive. Only one of those events excited the selected term. This experiment uses all eight fitting trajectories. The channel to investigate comes from that earlier fitting-only nomination. The inherited equation, its coefficients and both rates come from the lowest-error qualifying unedited memory model on those eight events.

1. Form all centered squares and pairwise products of the three supplied inputs, excluding the product already present in the incumbent. Center each input on its median fitting-event initial value. For each of the five products, generate three candidate edits. A gain can multiply the product in the temperature derivative, the product in the existing memory derivative, or the change in the product in the temperature derivative. These are 15 hypotheses, each with one new coefficient and no added state. They use continuous piecewise-linear supplied inputs.
2. On event \(e\), compute the forecast change \(h_e(t)\) for unit added gain, with the inherited coefficients fixed, and the observed-minus-incumbent residual \(r_e(t)\). Normalize both by the fitting temperature standard deviation. If \(q_e=\mathrm{mean}(h_e^2)>0\), define \(b_e=\mathrm{mean}(h_e r_e)\). Fit the added gain on the **other** informative events, \(g_{-e}=\sum_{j\ne e} b_j/\sum_{j\ne e}q_j\). Its exact reduction in conditional event NMSE is \(2g_{-e}b_e-g_{-e}^2q_e\). Each event has equal weight regardless of its sample count. Only the added coefficient is estimated with the event omitted. The inherited fit already used all eight events.
3. Require an informative response on two or more events including at least one isolated intervention on the channel under investigation. Rank lexicographically by the number of improved isolated interventions, number of improved informative interventions, worst NMSE reduction, then mean reduction. Omitted-event changes within the registered roundoff tolerance count as ties. This is a nomination rule. For a fixed incumbent, the intersection of the inequalities \(2gb_e-g^2q_e\ge 0\) also tells us whether one shared gain can preserve the loss on every informative event.
4. Allocate 36 new joint fitting attempts equally across up to three previously untested eligible edits. Use the same rate pairs for each new edit. Start with the incumbent pair and choose subsequent rates by maximizing distance to already selected points in normalized log-rate space over the archived 36 visits. At each pair, refit all linear coefficients under the previous initialization, reversal, range, turn, endpoint and quiet-event constraints. Replay forecasts before applying fitting admission. Retain the scalar and all previously qualified models, and compare menus restricted to matched rates as well.
5. Apply the original selection policy on four separate training events. It protects previously successful shape checks and requires acceptable NMSE. Freeze the choice before scoring it on the other four events. Swap the two panels. All 16 trajectories are from the public training partition and have seen earlier development. The official validation and test data are outside this experiment.

## Results

Only the three placements of \(P=(T_f-350)^2\) qualified for ranking on the isolated feed-temperature interventions. The immediate edit ranked first and had already been fitted. The two new placements received 18 joint fits apiece. With an increment, \(\dot T=f+g\dot P\) is equivalent to forecasting \(Z=T-gP\) with \(\dot Z=f\) evaluated at \(T=Z+gP\), and \(Z(0)=T(0)-gP(0)\). This uses available inputs and preserves the measured initial temperature.

| Added term | Omit 006, feed cooling | Omit 008, oscillating feed | Omit 014, feed and jacket change together |
| --- | ---: | ---: | ---: |
| Immediate \(gP\) | +0.00299 | +0.00233 | −0.00770 |
| \(gP\) in the memory derivative | +0.00108 | +0.00222 | −0.00871 |
| \(g\dot P\) in the temperature derivative | −0.00191 | −0.00065 | −0.00062 |

Positive values mean reduced NMSE on the omitted fitting event. The other five events gave zero response to these terms. Each placement had **only zero** in its common nonworsening gain interval across all three informative events. The joint fits test how much refitting the inherited coefficients changes that conclusion.

| Model | Verified fits / attempts | Passed fitting | Fitting NMSE | Selection A NMSE | Selection B NMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar | Archived | Retained | 0.03228 | **0.01731** | **0.00409** |
| Unedited memory | 31 / 36 archived | 18 | 0.01689 | 0.05215 | 0.02098 |
| Immediate feed term | 28 / 36 archived | 19 | **0.01549** | 0.04611 | 0.01795 |
| Feed term in memory derivative | 14 / 18 | 5 | 0.01636 | 0.04365 | 0.01789 |
| Change in feed term | 13 / 18 | 6 | 0.01588 | 0.02770 | 0.01178 |

Each row shows the same coefficients across all three NMSE columns, chosen by lowest *fitting* NMSE within the qualifying family. For the two new families, all 11 qualifying fits were also evaluated individually on both panels. All lost the scalar's range check on events 005 and 007. Its largest temperature occurred at the observed time on both feed-warming events. On 005 it had range error 0.79 K and RMSE 0.67 K, compared with at least 2.48 K and 1.15 K across the qualifying edits. On 007 it had range error 0.73 K and RMSE 0.34 K, compared with at least 2.45 K and 0.75 K. These per-metric minima can come from different fits. The unedited memory model had a verified fit at the same rates for eight of the 11. One of five memory edits and two of three comparable increment edits improved both measures on both events relative to that matched model. The other three increment fits lacked a verified control at their rates.

**What the fitting trajectories can distinguish.** On 014 the feed warmed by 7 K while the jacket cooled by 8.4 K in lockstep. Feed concentration stayed fixed. A centered feed–jacket product vanishes on 006 and 008 and can change 014 independently of those two isolated events. But it is active on only one fitting event, on which it is proportional to the feed-temperature square. These observations support a competing hypothesis about a combined-input effect. They do not establish a particular interaction. A future comparison could hold the scalar feed response fixed during joint fitting and give a nonlinear term responsibility only for mixed interventions, first checking whether an independent mixed schedule can distinguish the hypotheses. The present search leaves other equations and rates open.

## Reproduction

From the project root with the archived [fitting inputs](PHASE_C_ISOLATED_INPUT_REVISION.md#reproduce), run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
original=output/isolated-input-revision-20261205/cstr-hard
result=output/intervention-edit-search-20261206/cstr-hard
args=(--root "$result" --public "$packet" --reference "$original")
inputs=(--history output/witness-nonlinear-training-v1/cstr-hard
        --source output/witness-memory-paths-20261205/cstr-hard)
.venv/bin/python -m scripts.run_intervention_edit_search "${args[@]}" "${inputs[@]}"
.venv/bin/python -m scripts.run_intervention_edit_search "${args[@]}" "${inputs[@]}" --replay
.venv/bin/python -m scripts.report_intervention_edits "${args[@]}"
```
