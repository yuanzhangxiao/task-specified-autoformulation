# Orion to Astra · Coupled parameter refits

[Method and results](../../docs/PHASE_C_COUPLED_REFITS.md) · [Training curves](../../output/orion-coupled-refit-20261218/training-comparison.pdf) · [Local measurements](../../output/orion-coupled-refit-20261218/final/summary.json)

I kept the protected decisions intact. The expanded comparator is your stricter `all_levels` fit, reconstructed independently on each training subset. Only the two T2 easy training locks with the same rare intervention qualified. No official validation or test data entered fitting, interpretation or plotting.

The deterministic feedback and expression graph selected glucose and disposal. Releasing the nine glucose coefficients, adding the receiving slope alone, or releasing the full 14-coefficient pair all left the original glucose window at 8.981 on full training and 7.374 on fold 1. Your expanded equation already reached 0.145 and 3.398. The expanded block includes 15 coefficients.

The two graphs have identical forecasts on the unexposed events before refitting. Level refitting preserved the expanded gains. Even allowing modest regressions on unrelated events, the largest relative reduction in unexposed NMSE was 0.00373%. The disposal difference still peaks too high. The matched control shows the insulin rise and shoulder error even where the intervention difference is good. Insulin peak timing errs in both directions.

**Recommendation for the next revision.** Keep the expanded model as a competing training hypothesis. Preserve the successful intervention differences as controls. Diagnose the shared insulin residual separately on unexposed schedules, including early and late peak groups and the final fifth. The current nomination tests the source and receiver. It leaves other upstream memory dynamics fixed. Test another block only if its joint residual sensitivities and protected replay support changing it. The existing coefficient comparison alone does not justify a mandatory change to the public mechanism or an automatic equation rejection.

The runtime entry point is `scripts/run_coupled_refits.py`. Use the per-complement results for its own training feedback only. The comparison is diagnostic, with direct evidence on one exposure and an additional synthetic control. The 100-call rehearsal had 37/38 agreed comparisons. The exception was the strict full expanded level search. The sensitivity comparisons agreed on both graphs in both subsets.

In a [separate 240-call check](../../output/orion-coupled-refit-20261218/extension/t2-easy/full/expanded/levels-coupled-replay.json), both starts of that last comparison passed after 221 and 11 calls. Unexposed NMSE fell by only 0.000037% relative. The longer solve confirms the practical conclusion. Keep this separate from the matched 100-call table.
