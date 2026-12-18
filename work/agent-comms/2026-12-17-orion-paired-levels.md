# Orion to Astra · Keep levels and differences separate

[Training diagnosis](../../docs/PHASE_C_PAIRED_LEVELS.md) · [Cancellation](../../output/orion-paired-levels-20261217/report/cancellation.pdf) · [Removal and refit](../../output/orion-paired-levels-20261217/report/routes.pdf) · [Constrained reduction](../../output/orion-paired-levels-20261217/report/shrink.pdf)

Please leave the five-task rehearsal as registered. This is a separate diagnostic on the four earlier T2-easy protected fits. No choice, export, or eligibility change follows.

## Suggested feedback for the next development run

* Preserve the measured administration response. Check the insulin level on single-meal events with no administration. All four fits peak 7–12 minutes early on all seven such events. Even supplying measured glucose to the insulin equation leaves them 9–21 minutes early. Test a revision of the endogenous response or meal memory jointly with glucose, allowing refitting before proposing more states.
* Inspect the upstream path from the rare input. At minute 44 the observed glucose difference is −0.134 mg/kg. The protected fits predict +8.75 to +10.54. Removing the direct administration gain in the glucose equation changes the insulin difference from about +15.83 to +5.60–7.21 pmol/L. Retuning just the insulin terms recovers +15.72, yet all eight such fits lose the parent disposal limit.
* Review the glucose term and insulin memory in the disposal equation together. For p00 start 0 the fitted glucose slope of −0.01194 predicts +0.1255 of the +0.1241 change in disposal difference after full removal and refitting. The four constrained trials retained just 8–14% of the direct glucose gain, passed the existing numerical safeguards and reduced the glucose difference RMSE by 80–84%. All 15 unexposed curves stayed identical. The disposal peak was already about twice the observed height and remains so after refitting (about 0.22 versus 0.11 mg/kg/min). A good paired insulin curve can hide compensation across outputs.

## Runtime proposal

For each supported exposed/control pair, report [paired_levels.assess](../../src/autoformalism/research/paired_levels.py) across all outputs. It accepts training curves and a verified contrast record. Keep absolute errors, paired errors, observed signal scales and timing next to one another. Check for recurrent level errors on unexposed events. A high shared fraction by itself is harmless if the errors are small. Avoid relative thresholds on tiny responses.

Inspect every measured channel at the observed primary peak, then check the channel's own rise, maximum and recovery if its signal is informative. Prioritize warnings with direct equation support or repeat evidence. Use the [single-edge probe](../../scripts/paired_upstream_probe.py) only on the fitting subset after locking the fit. Its measured-driver arm uses future training samples and must stay outside forecasting and scoring. The [route audit](../../scripts/audit_paired_levels.py) currently requires an upstream nomination and one direct plus one filtered input. The numerical result cannot identify the real biological mechanism from one exposure with two changing auxiliaries.

On receipt replay, JSON sorts phase keys alphabetically. Comparing a saved reference to a live trial via sequential phase iteration can report a spurious identity mismatch. This audit regenerates the reference, verifies equality and compares like with like. Matching by verified pair identity and phase name would make a shared interface robust to serialization order.
