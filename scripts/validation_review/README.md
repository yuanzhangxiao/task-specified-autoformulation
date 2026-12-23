# Phase C official validation

Open **REPORT.html** locally. Select a variant and target to inspect every
validation event. Use **Inspect** to see a larger plot, measured and predicted
turning points and the checks used by the frozen evaluator. **Plot error**
shows prediction minus observation. The equations and conditions in the
lower section correspond to the selected event. The report is self-contained.

## Reading the results

The method uses a supplied formal specification. Training determined the
model and the order of numerical fallbacks. Every forecast uses only the
initial target observations, time, fixed covariates and permitted input and
auxiliary histories. Later target measurements enter scoring and plots only.
All predictions were recorded before the validation outcomes were scored.
Earlier development work used some validation examples. Keep the separate
test evaluation closed until it is authorized.

After the first sample, squared errors are divided by the target's
training population variance. The primary metric averages these errors
over time samples, targets, events and variants in that order. The secondary
metric first averages variants within a numerical training panel and then
gives panels equal weight. Multiple variants may use the same numbers
with different channel names or specifications. Some different panels
can also share target measurements.

## Files

| File | Contents |
|---|---|
| variants.csv | One row per registered variant with training and validation NMSE. The panel column is the official training group. |
| events.csv | Event scores, fallback flags, overlap of schedules with training and numerical agreement. |
| targets.csv | One row per event and target. Start error is signed. RMSE uses original units. |
| forecasts.csv | Observed and predicted curves at every sample, including the unscored start. |
| features.csv | One row per component. A feature requires all its components. Count unique variant, event, target and feature combinations for the feature denominator. |
| inputs.csv | Input variation and comparison counts. Zero comparisons leave a response untested. |
| responses.csv | Matched changes, evaluated per target. Subtract off from on. The two schedules may also differ in supplied auxiliaries. |
| equations.json | Exact internal equations and initial conditions reconstructed from the deployed fit. Event order within a variant follows events.csv. |
| summary.json | Official results and identifiers of the individual scores. |
| verification.json | Committed inputs, outcome and score identities, coverage and integration checks. |
| audit.json | Independent reconstruction of source correspondence, starts, domains and numerical losses. The auditor used the frozen diagnostic records for feature totals. |
| checksums.txt | SHA-256 of the contents of each listed file. |

The equations use solver coordinates. Internal signals can be transformed
and the internal clock can be rescaled. The model archive and frozen
software are required to replay forecasts. The checks on measured shapes
are engineering tolerances. Structural path checks and forecast scores
do not establish a causal mechanism.

These files contain validation observations. Keep them outside construction,
fitting and selection workflows.
