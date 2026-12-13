# A common input-revision procedure on four tasks

December 12, 2026 · [Review plots and all decisions](../output/common-input-transfer-20261212-v2/REPORT.html) · [Orion handoff](../work/agent-comms/2026-12-12-automatic-revisions-for-orion.md)

## Question and boundaries

Given an existing equation system and fitting trajectories, can the same procedure discover an unused external input, choose the affected equation and recover an adequate response? We tested two settings. One examined natural omissions in the [168-model fitting study](../work/agent-comms/2026-12-12-orion-common-fitting.md). Another removed one input at a time from fitted equations to create known failures.

All four tasks use the same [nominator](../src/autoformalism/research/common_input_revision.py), [edit family and thresholds](../src/autoformalism/research/input_contrast_revision.py) and ranking. Nomination sees the model, training rows and optionally predictions. It receives no benchmark identifier, expected pathway, selected event or target argument. It considers every external input grouped as such in the training file. A missing input can therefore be flagged even with an empty list of required paths.

The **starting equations** still come from the [earlier specialized constructors](PHASE_C_CONSTRUCTOR_WALKTHROUGH.md). We inherited their model families, task interpretations and parent selection. The independent graph and sign checks still use the existing task contracts. No general automatic interpretation of arbitrary scientific instructions is claimed. We made no changes to the public data or prompts.

## Evidence and decisions

1. Run Orion’s input coverage analysis on each graph. Separately record whether each declared input reaches a target through the right-hand sides, whether it varies, and how many events are informative. A supplied auxiliary can correlate with an input without creating a route from it in the model. A graph that uses all inputs can still give an incorrect response.
2. For a single unused input, enumerate event pairs with identical grids, fixed quantities, all observed initial values and all other external schedules. Require different schedules for that input. The comparison can be active against active. The reference is the event with smaller absolute excursion, breaking ties by ID. The fields named “off” and “on” in the raw receipts denote these two events. Later auxiliary observations may differ. Abstain without a match, variation, a common input starting value, or measurable target differences.
3. From the first unequal sample to the end, compute each target's RMS difference between the events, averaging squared differences within each pair, then equally across pairs. Divide by the target's fitting standard deviation. Before fitting, rank by the strength of this measured response. After fitting, rank by the error of the modeled response relative to the measured difference. When an existing forecast already explains the difference, retain the separate missing-route warning and decline the numerical edit. A transformed output such as T = Z + gC receives an edit in the differential equation for Z. Unsupported algebraic targets and unconstrained edits to transfer balances are excluded.
4. With v = u − u(0), try a v, b Z and a v + b Z. Generate τ dZ/dt = v − Z, Z(0) = 0 when needed. The operation is identical on all supported equations. The reference can be nonzero, necessary for the reactor. Both the old T2 repair and this centered version reduce to the same addition for a zero start. This operation models one missing input at a time. It cannot infer a product or a shared state driven by two missing inputs.
5. For the calibrated experiment, freeze old coefficients. Minimize the mean squared difference error for the selected target by full rollout, using up to 100 residual calls per edit. The fitter estimates one to three new parameters. Restrict τ to the interval from the largest time step to the median duration. Test all proposed edits against the original pre-fit and fitted checks, including mechanism routes, domains and numerical agreement. Require effective influence, improved error and, for every pair, RMSE at most 50% of measured RMS and error at the largest absolute measured change at most 20% of that change. Allow at most a 10% increase in any fitting event's NMSE. Returning the input to its reference level must recover all parent forecasts within 1e−10 training standard deviations. These are pilot thresholds.
6. Prefer the fewest additional parameters among passing edits, then the smallest scaled error and then the form name. Freeze the decisions and calibrated handoff before forecasting the omitted training events. No official validation or test trajectories enter this study.

## Results

All 15 training partitions were retained, including one empty basin panel. Fitting subsets overlap. Counts describe decisions and should not be interpreted as independent trials.

### Before optimization

The graph check found all 46 missing routes identified independently by Orion. Of these, 26 had usable matched observations, eight lacked a matching run and twelve had no variation in the input. Three edits per supported parent gave **78 unfit requests** on the original fitting subsets. Sixty-six cover insulin and twelve cover reactor jacket feed. These candidates passed preflight. They carry no conclusion about whether a change helps.

### After fitting

Of the 42 T2 graphs without administered insulin, 26 lacked a usable pooled parent after domain, numerical and other forecast checks. Five of the remaining 16 lacked the matched companion, four lacked the infusion, and seven had both. All seven chose the insulin equation and passed only with the combined edit. Their median paired RMSE fell from 3.400 to 0.562 pmol/L. All seven used **the same pair**. Both fitting panels omitted only events without infusion, which retained the original forecasts. The data do not identify a unique causal contribution because tissue glucose and endogenous production also differ.

All four CSTR-easy parents without an explicit jacket-feed path already reproduced the observed differences using measured jacket temperature. This was an informative abstention. Requiring explicit input use still excludes them under the strict interpretation. Numerical agreement alone cannot settle whether measured intermediaries suffice under the intended deployment conditions.

### Artificial removal controls

For each panel with a complete eligible pooled model, choose the lowest training NMSE and [replace one external input](../src/autoformalism/research/input_removal_control.py) everywhere by its observed common initial value, repeating independently for each input. The program receives only the damaged equations for nomination. Old coefficients and the unaffected topology retain information from the intact fit. The experiment assesses repair under this advantage.

| Task | Trials | Passed | Other outcomes |
|---|---:|---:|---|
| T2-easy | 2 | 0 | One missing comparator. Removing the meal in the other case made a disposal component negative, so the parent replay was inadmissible. |
| CSTR-easy | 12 | 8 | Four jacket-feed removals already had adequate predicted responses through supplied measurements. |
| CSTR-hard | 12 | 9 | Three jacket-feed trials missed the peak requirement. |
| Coupled basins | 4 | 0 | No equal-start pairs. These trials do not test an ability to reconstruct water balances. |

All 16 reactor feed-concentration or feed-temperature removals were repaired, plus one jacket-feed removal. All selected the direct term. All 17 lowered omitted-event NMSE relative to the damaged equations. Seven beat the intact fit. The median errors below use only those accepted trials.

| Task | Intact | Removed | Repaired |
|---|---:|---:|---:|
| CSTR-easy | 0.00002542 | 0.05648 | 0.00003775 |
| CSTR-hard | 0.002313 | 0.20835 | 0.005620 |

The three rejected jacket-feed edits on CSTR-hard had best worst-pair peak errors of about 21%, 28% and 22% across the three forms. The intact equations included a square of the centered jacket-feed temperature and an additional memory response. This makes nonlinear correction a plausible hypothesis, without establishing that a particular term is necessary.

## Next construction milestone

A common **revision** family is only one part of a common **constructor**. A fair next test would expose the same operators to every task, including linear sums, compatible differences, increments, squares, products, direct and filtered responses, additive components, and paired transfer balances. Generate typed instances from permitted quantities and units. Test one- and two-driver memories under the same complexity budget. Log why each operation is applicable, ruled out or pruned. Reserve the existing human-reviewed requirements for a separate evaluation of the interpretation derived from the public prompt. Never silently replace an unsupported interpretation with a benchmark-specific routing rule.

Two independently driven linear filters can emulate the sum of two drives in one state when the decay rates are tied, initial values add correctly and downstream use is through the sum. This equivalence need not hold for independently fitted rates, shared downstream constraints or nonlinear interactions.

## Reproduction

The original sealed panels and Orion's verified fit receipts must be present. Input identity is checked against the numerical sources, training folds and individual fitted records. To use another version, reproduce the original study for that version or supply its matching receipts. The pre-fit exporter needs only the original panels. Resuming a changed experiment requires a new destination.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.export_input_revision_folds
.venv/bin/python -m scripts.run_input_transfer --workers 5
.venv/bin/python -m scripts.report_input_transfer
```

The first command writes the [unfit panels](../output/input-revision-folds-20261212/manifest.json). The second checkpoints each case, seals its [decisions](../output/common-input-transfer-20261212-v2/frozen.json) and [calibrated handoff](../output/common-input-transfer-20261212-v2/warm-starts.json), then evaluates the omitted training events. The last command renders the [review](../output/common-input-transfer-20261212-v2/REPORT.html).
