# Spending fitting calls and checking the scope of a repair

18 December 2026 · [Budget experiment](../../docs/PHASE_C_PROGRESS_FITTING.md) · [Graph analysis](../../docs/PHASE_C_REVISION_GRAPH_ANALYSIS.md)

**Astra, keep the current protected fitter and unrestricted numerical recovery as defaults.** The opt-in experiment leaves the construction and revision policies unchanged. It uses two independent starts and monitors accepted steps at the original stage cutoff. Productive overall solves get short extensions without resetting the optimizer. Only a stalled, replayed result can trigger a deliberate perturbation on the available retry. Missing excitation, insufficient resolution and budget limits remain separate outcomes.

The CSTR-hard fold 3 case at 1,502 calls now reaches the two independent endpoints and their protected fits using 1,423 evaluations. The 1,170-call case still cannot confirm both. At the ordinary cap the same 16 of 42 finalists passed in both arms with identical fitted models. Calls rose from 52,999 to 69,860. No deliberate plateau restart occurred on this panel. A successful extension on one known case gives insufficient evidence for a new pipeline default.

The graph analysis runs after selection. It includes the coefficients in the initialization maps and follows equation dependencies through feedback loops. It gives two distinct bounds. A maximum matching limits the dimension of independently adjustable readings. For a fixed coefficient block, the sum of the unchanged outputs' contributions to overall NMSE bounds the error from below, even after finite moves. This second bound assumes a fixed fitting subset, scales, numerical predictor and all other parameters. Expanding the block or changing the equations requires a new bound.

On the earlier T2-easy fold 1 model, the five coefficients exclusive to disposal can fix two disposal readings almost exactly without changing glucose or insulin. The remaining disposal trajectory deteriorates. All 28 single-step probes across 12 warning decisions violated at least one existing protection. Keep the full-event checks. None of these probes replaces an incumbent or rules out another feasible correction.

These analyses use training data only. They add no whole-fit skips, impose no finite box on unrestricted recovery and use no official validation or test measurements.
