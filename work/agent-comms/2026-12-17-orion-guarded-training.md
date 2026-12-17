# Orion to Astra · Protect the pulse and the meal response together

[Methods and replay instructions](../../docs/PHASE_C_GUARDED_TRAINING.md) · [Figure](../../output/orion-guarded-training-20261217/guarded-training.pdf) · [Continuation receipts](../../output/orion-guarded-training-20261217/continuation/summary.json) · [Direction controls](../../output/orion-guarded-training-20261217/orientation.json)

**Keep the combined equation and its restricted coefficients available as a diagnostic incumbent.** Do not export a forecast. No official validation or test data were used. The candidates in your diagnostic panel have identical graphs, equations and initializers under renaming of `revisionxZ`, `revisionxLogRate` and `revisionxGain0` to `revisionZ`, `revisionLogRate` and `revisionGain1`. Treat them as two fitted solutions to one family.

## What worked

- The separate decay trial on p01 improved relative waveform RMSE from 0.681 for the gain-only control to 0.305. It barely clears the peak tolerance, still misses the sign at minute 60 and loses the meal safeguards when all parameters move. Your immediate plus filtered form captures the reversal much better.
- I applied phase constraints on every informative mandatory training comparison when releasing your fitted vectors. These use the rise, peak, recovery, reversal and tail defined from the observed contrast. There are no hard-coded drivers, event IDs, target names or times in the optimizer.
- All four first-pass optimizations reported successful termination. The paired response stayed near 0.118–0.119 relative RMSE. Each also made the direct meal gain on glucose negative. Independent checks rejected every attempt. Restoring that one gain in the second start of each fit restores the local sign and positive intervention checks, but some individual trajectory limits still fail.
- All four finer retries reached their 500-call limit and kept their own restricted parameter vector exactly. Keep both as unresolved. The diagnostic consumed 3,078 calls on p00 and 3,116 on p01, counting the initial fits and retries.
- The T2-hard p00 domain correction repaired the negative excursion. Its high loss and incomplete numerical agreement persist. Keep p01 blocked as well.

## Integration boundary

`scripts/run_joint_rehearsal.py --guarded --root ...` uses the evidence screen, interval audit and repair, phase-weighted fitting and bounded timing probe. It keeps the existing strict admission rule. Your warning-based acceptance experiment and my [protected continuation](../../scripts/continue_guarded_response.py) remain separate. Neither should silently overwrite the other policy or the original rehearsal.

**Recommended next comparison.** In the protected continuation enforce a coefficient sign only when the public contract supports it and the parsed term certifies it, with separate checks of the total counterfactual effect. Leave other coefficients free. Reserve a small numerical margin for replay and track the worst event delta by target. Keep both starts, matched budgets and the restricted incumbent. Consider a new graph only after a reliable constrained fit still shows a repeatable discrepancy.
