# Can changing the response rates preserve the individual event errors?

19 December 2026 · Follow-up to the [conditional bound](PHASE_C_RESPONSE_PAIR_LEVELS.md), specified after the linear-coefficient study. The primary recommendation and omission scores stay fixed.

## Eligibility and budget

Consider the full set of training decisions and complements. Require an existing exact-preservation repair on the original graph. First try the existing affine step. Only if it supplies no qualifying model and the two individual errors are still not protected, run one more local search starting at the exact repair. A matrix/replay disagreement requires investigation and cannot trigger a search. The same conditions apply to every packet. No prescribed benchmark, intervention, output, event index, sign, event time, latent role or rate appears in the algorithm.

Open all supported parameters outside the ancestor equations and initializers of the other targets, including rates if present. Charge at most 60 trial rollouts using Orion's existing local solver. Report sensitivity calculations and finer independent guard replays separately. Check up to three checkpoints, last, previous and middle. Never use an omitted error for fitting, ranking or deciding when to stop. This procedure is heuristic. In particular, a failed solve cannot exclude feasibility.

## Objective and guards

Write \(L_i\) for the nominated output's individual post-start NMSE on each event of the pair and \(b_i\) for the parent error. Minimize

\[
 \sum_{i=1}^2\max\{L_i/(b_i+\epsilon)-1,0\}^2.
\]

Here \(\epsilon\) is half the existing numerical slack in the objective. The final guard uses the usual full allowance. An initial implementation using the entire allowance to guide the solver left an otherwise successful synthetic fit beyond the limit by 5 × 10⁻¹⁵. We reserved the other half for numerical error and replayed both versions of the guard without changing acceptance. Linearize the private rollout with Orion's tangent solver. For a locally quadratic ratio \(r=a+2b^Td+d^THd\) with \(a>1\), use constant \((a-1)^2\), linear term \(4(a-1)b^T d\), and quadratic term \(d^T(2(a-1)H+4bb^T)d\). Use the actual nonlinear objective on each trial. A zero objective alone is insufficient.

Preserve the original mechanism, sign, domain, individual loss and intervention checks. Use the earlier timing solver's first protection rule to constrain the nominated response relative to the successful exact refit, including its RMSE, extremum timing error, and the points at the measured extremum, half recovery, sign change and rebound when available. Require both individual losses at or below the original values within numerical slack, and recheck the original criteria and protected predictions independently. Among successes prefer smaller response RMSE, then lower pooled training loss. On failure keep the previous model and disclose the remaining level cost. Any added fits on training complements require a separate omission readout before claims about their performance.

## Matched control with the original response guards

The first run above retained the individual level cost. To distinguish a search limitation from the effect of stronger response protection, repeat the same starting point and solver budget with the original acceptance limits on the target waveform, pointwise response, magnitude and timing. The companion equations and predictions must still be identical. Keep the two results separate. This control was added after the landmark result was seen. Do not pick its result by comparing omitted errors.
