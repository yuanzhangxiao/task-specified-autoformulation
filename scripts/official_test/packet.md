# Phase C held-out forecasts

23 December 2026 · Milestone 5 · Frozen primary · Private research packet

Open **REPORT.html** in a browser. It is self-contained. Use **Scores** to
choose an event and **Trajectories** to inspect every measured target,
forecast, source signal and fitted equation. Hover over a plot or use the
arrow keys after focusing it. **T2 response** is a separate diagnostic.

## Reproduce the main numbers

With Python 3.10 or newer, run `python3 check_packet.py TEST.zip` in the
directory containing both files. The check uses only the standard library.
It compares the archive with its file list, verifies the registered primary
receipt and recomputes all 240 per-target errors and their averages from
the CSVs. The checksums detect accidental damage. For provenance compare
the ZIP SHA-256 against the separately published digest in the project.

Take the population standard deviation over every training value for a
target, including initial samples. Divide each post-start prediction error
by that value and square. Average first over times, then targets, events
and finally the 28 presentations. The secondary panel mean gives the same
weight to the 16 groups of numerical training data. Repeated presentations
are dependent. The same underlying physical event may occur in more than
one panel. All 168 events count, including the worst.

## Files and conventions

- `variants.csv` and `groups.csv` cover the three splits. Use the `by`
  column to read one grouping at a time. Different groupings overlap.
- `events.csv` supplies the schedule name, starting measurements, constant
  covariates, step refinement checks and whether a design had occurred
  earlier. An identical clock and input can have different auxiliaries
  or initial conditions.
- `forecasts.csv` gives the observations and predictions in original units.
  Each first sample is shown with `scored=False`. Error is prediction minus
  observation. `targets.csv` gives training scales, starting errors, RMSE,
  NMSE and the point of greatest absolute error after the start.
- `signals.csv` gives the permitted inputs and auxiliaries. Masked tasks can
  omit units. `tasks.json` gives the supplied formal requirements.
  `models.json` contains the fitted equations, solver coordinates, initial
  values and numerical discrepancies for every event. It is an inspection
  export. Use the frozen method archive for solver replay.
- `features.csv` gives a row per applicable component. Group by variant,
  event, target and feature to count complete features. A missing predicted
  turning point can fail a check. A group passes when every component passes.
- `responses.csv` covers within-test pairs only. Comparisons start at the
  first differing sample of one input. `observed` and `predicted` are signed
  differences at the largest absolute observed difference. Adequacy requires
  an informative signal, RMSE at most half the measured root mean square
  difference, and at most 20% error at that point. Other supplied signals
  may change. No causal claim follows.
- `supplement.csv` and `supplement_series.csv` use the prespecified T2
  contrast with a meal-only **training** reference. In the series, `input`
  is the active infusion, `observed` and `predicted` are differences, and
  `off` and `on` denote levels without and with infusion. These comparison
  rows add no observations or checks to the primary score.
- `training.json`, `validation.json` and `test.json` are official receipts.
  `audit.json` contains independent checks on starts and pair counts.
  `reference_checks.json` summarizes the physical reference checks.
  `counts.json` contains descriptive counts. `receipts.json` records the
  linked identities. `checksums.json` is the ZIP contents manifest.

## Limits

Twenty-four variants used all previously reserved test schedules. Four
basin variants used six storms and controls registered after validation but
before test generation. The method was fixed before either test evaluation.
Public protocols and related development experiments were previously
available. The evidence concerns held-out events in these systems.
No test outcomes were used in construction, selection, revision or fitting.
The 28 public specifications left the observation-error law unspecified.
Their statistical mechanism assessments remain unresolved.

This packet contains test outcomes. Keep it separate from training,
proposal generation and model selection. Do not feed it back into the
frozen method.
