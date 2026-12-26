# Nine-system transfer pilot

26 December 2026. Companion to [efficient assessment](PHASE_C_EFFICIENT_ASSESSMENT.md).

## Scope fixed before scoring

Orion reviewed benchmark expansion v2.1 and ran the registered deterministic model builder with its existing budget. The local PLAN.md and AUDIT_PLAN.md set the primary comparison and diagnostics before forecasts. This document records an additional descriptive check after construction had begun and before the forecast batch was scored.

The population consists of all nine clean, named, hard canonical systems from `f503d9fc`. Each task supplies one formal interpretation and 16 training events of 601 knots. The review used the public design, including system names. The numerical engine receives the public training task, canonical numerical channel names and the supplied interpretation. No new LLM calls, trajectory-specific edits or system-specific rules. No validation, test, private schedules, hidden trajectories, or noisy evaluation.

- Fit the model from scratch to all 16 events and replay it on the same schedules. This is reconstruction.
- Fit even positions and forecast odd positions, then reverse. This is a training robustness test. Start positions are zero-based. Every event appears once in each comparison. The two halves can contain different information.
- Compare with a fitted linear model using filtered signals and with persistence of the initial value. Use the same fit events and measured starts in each arm. Scale errors on the 600 subsequent samples by the fitting population SD per target including starts, then average squared errors over times, targets, events and systems in turn. One missing forecast withholds the corresponding mean. Give counts, mark any common-subset comparisons and distinguish primary curves from fallbacks. No fit selects a model on its omitted observations.

## Additional check on the full training replay

For every requirement, use the strongest already recorded training contrast from [the independent check](../scripts/efficient_assessment/witnesses.py). The selection uses measured signals only. Rank witnesses by their minimum unavoidable absolute error in units of the observed target SD. The packet roster digest is `3f3b30a700fbf5abc59353caf676e3a0ace42c0f611753fb4eca2691180af9c3`. The recorded evidence file digest is `7155a06497d215fd60905f6741ef10f74e16bbd517728e56dc4fb2ad5dacf627`.

Compare each measured difference to the forecast difference at its original time. In the order reversal check, compare **both** extrema of the measured difference at the original times within the interval of common forcing. Count strict sign agreement at all of those times. Report amplitudes separately. A small correct sign can hide a large magnitude error. Withhold a model-level comparison if either forecast is missing, replaced by a fallback or belongs to a different model. Report unresolved clauses separately. The support calculation and the replay comparison answer different questions.

This is a descriptive diagnostic on a previously inspected training design. It changes neither the models nor the decision rule. It does not establish that the fitted internal mechanism is unique, that its scientific interpretation is right, or that the same relation generalizes.
