# Milestone 5 · held-out evaluation plan

23 December 2026. This document and the [machine-readable design](../configs/phase_c_heldout_design_v1.json)
are fixed before generating this Phase C test release. The primary method
and scoring rules have been [frozen](PHASE_C_FORMAL_FREEZE.md) since
`36ed7dfa`. The [validation results](PHASE_C_FORMAL_VALIDATION.md) and
[development comparisons](PHASE_C_FORMAL_ABLATIONS.md) are already known.
We run the original primary alone. No controls, refits, model selection,
LLM calls or tuning on this split.

## Held-out designs

Each of 28 presentations gets six scheduled events in source order. The
same 16 groups of presentations as in training define the panel average.
We expect 168 events, 240 target histories and 73,440 post-start target
samples. Counts include repeated views. The pooled estimate combines
two sources of designs. Report them separately too.

1. Use **all** reserved `test` entries in [Phase C protocols](../src/autoformalism/benchmarks/phase_c_protocols.py)
   for the original 24 presentations of T1, T2, the reactor and the device.
   The four digests bind the full ordered protocol lists in current public
   code. Both glucose dynamics use the same schedules. Preserve continuous
   forcing, the Phase C reset and both tiers. The protocols were visible in
   source before the method froze, and related tests or numerical audits
   exist in earlier phases. The held-out claim concerns this fixed evaluation
   on the Phase C release. It does not imply unseen simulators or that these
   input patterns were unknown to developers.
2. The [basin protocol](DETENTION_BENCHMARK.md) reserved no test schedule
   and calls for a separate design once the method is fixed. Freeze six
   new events **now**, after validation and before test generation. Keep
   the original geometry, initial measurements, clock, physical generator
   and observation law. One initially low pair receives a late upstream
   storm, a local storm, then both as separate events. One initially wet
   pair receives neither, a local storm, then that storm plus two upstream
   pulses. The design includes changes of one input at a time and forcing
   beyond the training peak. Apply the same events to the coupled basin and
   its independent control, at both noise levels. No search over storms,
   seeds, performance or starting values.

Basin pulses in the JSON use [center in minutes, half width in minutes,
peak in cubic metres per minute]. Add the triangles and interpolate on
the four-minute grid. Draw the entire noise sequence in event order as
in development, using NumPy default_rng and SeedSequence with root
20260919, case index (coupled 0, independent 1), noise index and new
split index 2. Scale by the **clean training** population SD for each
case. Set the first noise sample of each event to zero after drawing.
The generation law is evaluator information. The task documents supplied
to the predictor and the mechanism assessment stay unchanged.

## Order and safeguards

- Verify the method, environment, reference specifications, public
  development files and task bindings before issuing requests. Keep the
  evaluation release separate. Audit deterministic references using the
  existing independent solver, sampling grid, identity, reset and balance
  checks as applicable. A failed check is an incident to investigate,
  never a reason to choose a different intervention.
- Preserve all numerical presentations and check their equivalences.
  Flag duplicate full forecast requests within each task across splits.
  Preserve IDs in the key only. Give the numerical deployment only the
  registered implementation, sealed models, schedules and observed starts.
  Write immutable checkpoints. Record the full commitment for inputs,
  key and predictions **before** scoring. Verify deterministic resume.
  A replay checks the same run without generating a second evaluation set.
- Use the unchanged official scorer. Include every event and any fallback.
  A missing score makes the corresponding mean undefined. Report failures
  explicitly. Reconstruct errors independently from the saved arrays.
  Do not change a model or select a control using held-out outcomes.

## Reporting

Weight presentations equally for the primary training-variance-normalized
post-start rollout error. Also report the two registered secondary means,
raw units, event extremes, start errors, feature and intervention checks,
and numerical substitutions. Treat repetitions of a numerical panel as
dependent. Compare with training and validation descriptively. Retain
the 28 unresolved scientific judgments. No statistical mechanism claim
follows from these forecast errors.

**Supplementary response diagnostic.** The new T2 infusion has no
meal-matched, no-infusion control within the six test protocols. Compare
its fixed response with the 90 g meal-only training event, across all
eight T2 presentations. Use the registered difference convention, reporting
the largest absolute measured insulin contrast, both values there and
the response error. Flag changing auxiliaries. The comparison uses an
in-sample reference and cannot establish a causal effect. It contributes
no extra observation to the test score or the official intervention checks.
