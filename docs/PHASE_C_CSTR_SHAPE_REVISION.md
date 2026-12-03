# Automatic revision from repeated trajectory errors on CSTR-easy

The previous CSTR-easy parent reproduced the average reactor temperature reasonably well on some events while missing swings of several kelvin. This experiment asks whether the runtime can identify a recurring error on whole training events, select an equation to revise, and adopt an edit only if it preserves the parent's successful predictions.

## Decision rule

1. Fit the parent on eight public training events. On four separate discovery events, detect the measured excursion, interior peaks and valleys, their levels and times, the terminal level and the change over the final fifth of the schedule. Check quiet trajectories and stable final intervals only where the measurements support those descriptions. A stable measured interval is evidence about a trajectory. Equilibrium of the ODE would require an additional dynamical test.
2. Across observed targets, choose the target and feature that fail on the most events, with a minimum of two. Break ties by failure fraction, the registered feature order and target ID. CSTR-easy has one target equation. Here the data decide which discrepancy to act on and which edit, if any, to accept. Tests with multiple targets exercise the equation choice independently.
3. Fit each registered form on the same eight events and compare complete autonomous forecasts on the discovery events. Prioritize candidates that repair repeated failures and preserve earlier passes. Each policy advances up to two structural edits plus a refit of the original equation. The two libraries share fits for common candidates.
4. Fit finalists on twelve events and confirm on the other four whole training events. Accept a revision if it repairs the nominated feature on at least two of these events, preserves every parent-passed feature on each event, and increases no target's mean event NMSE by more than 0.01. Refit on all sixteen training events and check those protections again. The final refit check is in-sample.
5. Freeze the two policy decisions and coefficients together. Forecast every selected model and the incumbent from measured initial temperature and supplied trajectories. Seal every forecast before scoring validation observations. Stop after one round. The run is checkpointed and involves zero LLM calls.

Amplitudes use a floor of 0.10 times the fitting standard deviation for the target. The allowed error in excursions, turning-point levels, terminal levels and late changes is the larger of this floor and 20% of the observed excursion. A prominent turn requires prominence of at least the larger of the floor and 10% of the excursion. Peak/valley order must agree; timing tolerance is 5% of event duration. All applicable features on **every** event and mean event NMSE ≤0.10 must pass on both confirmation and validation to qualify. These are registered experimental thresholds. The public task specifies mechanisms and admissible inputs without specifying these thresholds.

## What the algorithm selected

The inherited library contained six concentration powers with two temperature responses, including the parent. The extended library also contained a new, researcher-defined balance operator. For each pair consisting of a supplied auxiliary X and external input F with the same declared units, it offers the hypothesis that a nonnegative contribution is proportional to supply after accounting for changes in the stored quantity. For the incumbent reactor balance this gives

```text
q = c(F − X) − k dX/dt
dT/dt = a(Tf − T) + b(Tj − T) + q
```

The algorithm generated the three unit-compatible pairs (C, Cf), (Tj, Tf) and (Tj, Tjf). Units make a pair eligible for evaluation. Physical checks and whole-event forecasts determine whether its interpretation works. The sign check requires nonnegative reconstructed heat over the supplied piecewise-linear segments. Both jacket-temperature pairings failed to yield an admissible screen fit.

Turning-point levels, terminal temperature and late changes all failed on four discovery events. The registered tie rule selected turning-point levels. On confirmation the selected concentration/feed-concentration pairing repaired the three events with a measurable turning point. It preserved all eight previously passing event-feature checks and passed 26/26 applicable checks. The incumbent and all finalists from the inherited library failed to repair turning-point levels on two confirmation events.

The resulting interpretation is that reaction heat tracks reactant consumption. The forecast uses **one** integrated state and four shared fitted coefficients. With stock X = C and feed F = Cf, it is evaluated as

```text
Z(0) = T(0) + k C(0)
T    = Z − k C
dZ/dt = a(Tf − T) + b(Tj − T) + c(Cf − C)
a = 1.00237, b = 2.50618, c = 80.19568, k = 80.04585
```

This realization uses current supplied values at each time and avoids numerically differentiating concentration for prediction. The four coefficients have different physical units. The two gains c and k were fitted separately.

## Forecast results

| Library | Confirmation joint passes | Mean confirmation NMSE | Validation joint passes | Mean validation NMSE |
| --- | ---: | ---: | ---: | ---: |
| Inherited, retained the frozen parent's equation | 0/4 | 0.25631 | 0/4 | 0.40426 |
| Extended, selected concentration and feed concentration | 4/4 | 8.4353 × 10⁻⁸ | 4/4 | 2.0054 × 10⁻⁸ |

On validation event `val_002`, the measured peak, valley and second peak fell at 4.8, 13.0 and 20.8 on the public time grid. The selected equation reproduced all three times. Its predicted excursion was 12.02938 K against 12.02933 K measured. The incumbent predicted a 0.70488 K excursion with no prominent turning points. Across the four validation schedules the selected model's event RMSE ranged from 0.00022 to 0.00136 K. The physical and shape checks evaluate these sampled schedules. No validation trajectory qualified as quiet throughout; stable-tail checks applied on three.

An independent numerical check integrated the direct temperature equation on each supplied piecewise-linear interval using DOP853 with relative and absolute tolerances of 10⁻¹². It agreed with the fitted model's transformed-state integration to within 5.1 × 10⁻¹² K on all four schedules. Replacing every future observed reactor temperature with zero left every forecast identical. [Audit receipt](../output/cstr-shape-revision-v1/independent-audit.json)

## Scope

CSTR-easy explicitly provides concentration and jacket temperature over the forecast horizon. With those auxiliaries the pipeline solved the registered **development forecasting task**. The concentration trajectory carries information about the reaction. This experiment did not establish the reaction rate as a function of concentration and temperature that could be used to predict concentration itself. CSTR-hard would require a separate assessment under its own observation contract.

The feature detector, repeated-error diagnosis, candidate ranking and protection rule work with generic target and event identifiers. For this experiment we supplied the reactor balance and a new stock-balance operator, informed by work on this benchmark. The software generated source pairings, fitted coefficients and selected the family without researcher intervention during the run. The inherited-library comparison quantifies what the same decision rule achieved without that operator. Both arms reused familiar development schedules. Final test data stayed closed. A fresh training-only run in an empty directory reproduced the complete frozen decision and fitted coefficients byte for byte.

[Forecast plots and decision evidence](../output/cstr-shape-revision-v1/REPORT.html) · [Previous two-benchmark rehearsal](PHASE_C_BOUNDED_REHEARSAL.md)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_cstr_shape_revision run
.venv/bin/python -m scripts.report_cstr_shape_revision
```
