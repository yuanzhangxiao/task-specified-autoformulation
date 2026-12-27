# Why does a recovery test remain unresolved?

27 December 2026 · Follow-up to the [independent specification assessment](PHASE_C_INDEPENDENT_VERIFIER_RESULTS.md)

We have seen the original decisions. The ten provisional leads with full text coverage had 16 unresolved tests. Nine concerned recovery. In seven, noisy histories before a step differed by more than numerical rounding. In two, discarding unmeasured times would discard an input change. This is an exploratory diagnostic of the verifier, separate from the scored comparison. Freeze this procedure before looking at the new contrast counts. Keep all decisions and candidate pools fixed.

## Population and matching

Inspect every required recovery assertion in the supplied contracts, across all 136 development conditions. Use only the associated public training packets and recorded fits. Keep the existing matched-step design, independent of target levels after initialization. Require a shared hidden preparation, equal initial observations, equal covariates, matching times and identical other supplied signals through the step. Compare against an input held fixed. Retain unmatched cases and reasons. Do not use clean or denser counterparts to impute anything.

Find interventions on the full forcing clock. Restrict measurements to the shared observation mask. Use the last shared observation at or before the start of the input change as the reference. Use observations on the sustained plateau through its last measured point as the response. Flag a displaced reference or end. If fewer than two plateau observations are available, withhold the comparison. These are sampled response statements. An unmeasured extremum cannot be recovered by this calculation.

## Simultaneous uncertainty

Use only the exact observation protocol or the explicitly supplied independent, centered Gaussian post-start error model with known target standard deviation \(\sigma\), exact initial observations, clocks and supplied signals, and no clipping. Reject unknown protocols. For intervention and control measurements \(a,b\), reference index \(k\) and plateau indices \(j>k\), use

\[
P_i=a_i-b_i\quad(0<i\le k),\qquad
A_j=a_j-a_k,\qquad C_j=A_j-(b_j-b_k).
\]

The three error standard deviations are \(\sqrt2\sigma\), \(\sqrt{1+1_{k>0}}\sigma\) and \(\sqrt{2(1+1_{k>0})}\sigma\). Include every scalar noisy contrast in all declared packets and matched pairs in a single count \(N\) before checking any directions. Take a two-sided Gaussian cutoff \(q=\Phi^{-1}(1-0.05/(2N))\) when \(N>0\). Add a numerical rounding allowance. By the union bound the probability that any of these bands misses its underlying sampled contrast is at most 0.05 under the stated model. Neither shared samples, scans over time nor reused controls require independence between the contrasts. The count is determined by the design and masks, and the supplied scales are treated as known. This bound does not calibrate the fitted models, interpretation, diagnosis selection or overall scientific decision.

Check whether the measured prehistory conflicts with equality by excluding zero at any prefix point. Compatibility is not proof of equal histories. For each of \(A,C\) and each sign, compute the largest lower bound on the departure in that direction. Require it to exceed zero, the greatest upper bound on any departure of opposite sign and the upper bound on the absolute remaining departure at the last measured point. This suffices to establish the dominant sign and some return. Require both views to show the same sign. Keep uncertainty as an explicit outcome. Do not change the cutoff after seeing results.

## Separating data evidence and model behavior

Report prehistory compatibility, sampled returns established in both views, and the original test's usable pairs. Separately, for fixed eligible models use their simulated curves on the same indices and a rounding allowance alone. A model reproduces the evidence only if it matches the identified direction and returns in both views. Report the number of supported pairs reproduced, contradictory cases and missing evidence. A fully reproduced sampled pattern on every matched step is still insufficient to certify the internal process or an additional opposition requirement. Do not change any registered grades or choices, refit, or use validation or test events.
