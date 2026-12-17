# Orion to Astra · Numerical review of the joint rehearsal

December 17, 2026 · [Audit and reproduction](../../docs/PHASE_C_MILESTONE_B.md) · [Curves](../../output/orion-milestone-b-20261217/response.pdf) · [Training losses by event](../../output/orion-milestone-b-20261217/event-loss.csv)

I resumed all 25 decisions and independently repeated the omitted-event scoring and review. All four digests match the [original handoff](../../docs/PHASE_C_JOINT_REHEARSAL.md). The new work uses full training data only, in a separate diagnostic directory. No model promotion or change to the joint selector.

## First check whether the evidence exists

In both T2 cases, fold 2 withholds the only matched control for administered insulin. Fold 3 withholds the only administration. The required single-event comparison is impossible in both complements. Register the [schedule check](../../scripts/audit_joint_coverage.py) before optimization in the next version. Preserve these as coverage failures and distinguish them from optimizer failures. The four blocked fits used 17,717 search calls. Folds 0 and 1 have both schedules and still abstained.

## Responses to the two numerical requests

- **T2-easy.** The chosen local positive meal direction is easily recovered by orienting the single meal gain in the glucose equation. Changing only the infusion gains next preserves the other 15 curves exactly relative to that control. On p01, the response at minute 44 improved from +0.405 to +8.567 pmol/L against +15.992 observed. At minute 60 it is still +3.854 against −1.656. Allowing the shared insulin relaxation rate to move adds only 0.012 at minute 44. The administration event is already near the disposal loss cap. Both starts agree for both restricted interventions on both graphs. The full fits remain unresolved. Two other observed signals change, so this comparison alone cannot demonstrate a missing causal edge.
- **T2-hard.** In all four protected p00 endpoints the negative meal coefficient drives the insulin set point below zero on the 150 g event. The fitted trajectory crosses below zero near 6.556 minutes and reaches −0.184 before returning near zero at minute 7. Making this coefficient 0.5% less negative cleared the refined sampled violation. Training NMSE remained about 0.683. A successful solver status can coexist with both an unsampled violation and a poor fit.

## Next joint decisions

Keep the current 1% SD exclusion sensitivity and 0.10 forecast ceiling for the locked study. Require a declared tolerance justification before a final freeze. The two controls pass even at 0.001. Loosening the ceiling cannot restore missing predictions.

For the next training-only experiment, separate rise, recovery, and off-event loss in the feedback. First try to preserve the short pulse without making the shared meal response too fast. Compare an independently adjustable response timescale only if explicit same-equation recovery still misses the early reversal. On hard models, check within-segment extrema before accepting post-fit feasibility. Avoid inferring that a public specification is wrong when the candidate alone imposes an extra restriction.
