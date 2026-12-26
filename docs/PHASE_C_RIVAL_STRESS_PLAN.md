# Follow-up design · can the experiment separate the alternatives?

This follow-up was designed after the first public fitting comparisons. The original results and arm definitions in [the plan](PHASE_C_RIVAL_PLAN.md) stand. Some compliant fits also changed between arms. A superior mean score need not survive a change in which rival was chosen. Hold the compliant prediction fixed and ask a different question for every requirement.

## Common reference

1. Use the compliant equation selected by the restricted arm on its fitting half, separately in each direction of the public training split. Compare the two saved opposition scores against this same prediction. Report changes in direction for claims isolatable in both arms and separately for the whole specification.
2. From every generated structural setting take its best fitting grid point (same tie rule as before). For each failure pattern retain the opponent closest to the reference prediction on the other half's **supplied conditions**. Compute the distance before using any later target measurement, normalizing each target by its fitting scale. The interval of time and the units are fixed as in the main study. Also check the specific parallel and supply alternatives to the reference at its matching rate setting, regardless of ties in fitting.
3. For an individual requirement compare a violation of just that clause if possible. Also calculate the closest violation without conditioning on the other clauses. For the whole specification compare all failures. Preserve opponents from the small search in the extended search. Report the minimum distance and all ties in failure pattern. Keep exact predictor equivalence, numerical near ties, a driver with no variation, rank deficiency and domain warnings visible. A zero fitted coefficient is a property of this realization. It cannot certify that an active mechanism is unidentifiable.

## What a prospective observation could resolve

Consider a hypothetical new experiment under these same conditions and exact starts, with independent Gaussian observation errors at each post-start sample of each target, all with standard deviation $\rho$ times its fitting scale. For any level-$\alpha$ test of the fixed reference against these selected opposition predictions, the least power is at most

$$
\Phi(\Phi^{-1}(\alpha)+d_{\min}/\rho).
$$

Here $d_{\min}$ is the smallest Euclidean distance in fitting-scale units and the test must control the probability of falsely challenging this reference. This upper bound follows by considering the closest single opponent. Report the largest noise fraction at which 80% power could be attained at level 0.025. These are illustrative tolerances under a hypothetical design. Use no inferred noise level, no pooling into a single test across the two halves and no posterior for real data.

## Additional statistical check

Use these automatically nominated alternatives to create **synthetic observations** in each of the 56 designs. Keep the reference unchanged. Use at most one closest prediction per exact nonempty failure pattern from each arm, retaining the restricted ones in the extended comparison. Collapse exact duplicate predictions within a pattern. Use all measured dimensions. Give the reference prior mass one half, divide the rest uniformly over available failure patterns, then uniformly among representatives within a pattern. Structural labels refer to the chosen equations with their fitted settings, including possible inactive terms. Do not interpret the labels as effective causation.

Use independent standardized Gaussian errors of 0.1 and 0.5 for sensitivity. These are stress conditions, not estimates of benchmark noise. Generate 1,024 observations per design and noise level, using this full working distribution. Include both the true-reference and false-reference cases, and split the latter into rivals already represented in the small comparison and rivals added by the generator. Use the same observations for both assessments. Compare the Brier score for the conjunction, the frequency of high posterior support for a false conjunction, any false decisive answer across clauses and conjunction, and the price in unresolved decisions. Keep the confidence test and its residual space fixed across arms. Do not pool these artificial measurements with actual observations. This is a conditional check under a finite predictive model. It is intentionally favorable to the expanded Bayesian model, whose prior generates the observations. Its purpose is to quantify sensitivity to omitted alternatives, not to estimate scientific accuracy on new systems.
