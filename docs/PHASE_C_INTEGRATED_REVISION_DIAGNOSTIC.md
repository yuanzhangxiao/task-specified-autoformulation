# When a declared path cannot transmit a particular intervention

This diagnostic was added after the development training review and before the release of new schedules. It uses the training rows and the already selected equations. It has no path back to generation, fitting, ranking or deployment. See the [registered plan](PHASE_C_INTEGRATED_REVISION_PLAN.md) for the primary question.

## Counterexample

Consider two runs with the same starts and different signals \(u\). A second common signal \(v\) is zero until time \(s\). The dynamics are

\[
z'=a u-bz,\qquad y'=c z v-dy.
\]

The path from \(u\) to \(y\) can be active outside this interval. No choice of shared coefficients can distinguish the two \(y\) traces up to \(s\). The runs can separate later through the memory in \(z\). Conversely, move the gate to the first equation by using \(a u v\) and remove \(v\) from the second. A pulse ending before the gate opens can have no subsequent effect. The order of the gate and memory matters.

Astra identified a training example of this problem during independent review. That example motivated the check below. It is exploratory. The comparison uses the unchanged estimator and includes every eligible assignment. The check is stricter than looking for graph activity somewhere and weaker than a full input-output equivalence proof.

## A sufficient equality test for these equations

Compare two rows on the same clock with the same complete observed start, fixed covariates, fixed hidden preparation and shared parameters. Keep only their common grid prefix. Begin with an empty set of potentially different states.

1. On each interval include as potentially different every external signal that differs at either endpoint.
2. Remove a product from the dependency graph for this interval if an external multiplier is identically zero in **both** events. Both endpoints must be exactly zero, under piecewise linear interpolation and scaling without shifts. The first factor must have a transform vanishing at zero. For instance, an inhibitory factor with value one at zero stays. A separate learned function conservatively keeps all its candidate arguments.
3. Close the set of possible differences from the previous interval and the differing inputs under all remaining edges. Include arbitrary-length paths within the same interval. Carry all potentially different states forward. A single observed equality, a near zero or a zero observed endpoint cannot erase memory.
4. States outside the closure have identical differential equations driven by identical histories and identical starts on this interval. Uniqueness implies equal trajectories through its end. This inductive proof holds for any admissible coefficients with well-defined solutions. A state inside the closure need not differ. Opposing effects can still cancel.

For each target and knot, unite proved equalities transitively. Fit a weighted constant within each disjoint class and sum its squared residuals using the original equal-target, equal-event post-start weights and population training variance. This gives a lower bound on attainable training NMSE. Half the largest measured span in units of the target standard deviation bounds the worst absolute error from below. Overlapping pairs do not generate independent contributions to either bound. Flags use the clean numerical tolerance of the main study. These are claims about noiseless trajectories and a specified family, not a test of physical identity. Algebraic readouts and missing primary models are outside this check.

## Reproduction

The independent pass over the selected points is part of `python -m scripts.information_revision.account`. Supply `--root`, `--public`, `--pin` (the training digest), and a separate `--dest`. For development also pass `--previous` with the certified local comparison. The command writes a sealed file for each assignment and a summary digest. Repeating with `--verify` checks the reverse traversal. It reads neither schedules nor answers. The `conditional` field records the absolute bound, blocked portions of pairs, first and last blocked samples, and number of affected samples. A count smaller than the span permits intervening equal observations.

Do not promote a repair from this check alone. Report (i) declared path, (ii) actual numerical activity, (iii) which training responses are still provably impossible, (iv) measured waveform recovery and (v) post-lock forecasts. A response can be visible and still be provably wrong over part of the observation interval.
