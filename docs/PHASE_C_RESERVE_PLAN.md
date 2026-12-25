# A fixed share of the error budget for training evidence

25 December 2026 · Final comparison for this assessment pass. The [previous replication](PHASE_C_REGISTERED_PLAN.md) improved mean probability scores and detection overall but lost 19 of 22 detections when the gain was small. These observations motivate this prospective rule. No earlier panel is a new test of it.

## Minimum positive reservation in a discrete rank test

Use one fixed question, design and priors before observing A. The [registered likelihood test](PHASE_C_REGISTERED_PLAN.md) yields nonnegative e-values $E_N$ and $E_Z$ for no input effect and for no history effect. Each has null expectation at most one. Preserve the original [ordered score](PHASE_C_ORDERED_THEORY.md), including its original history bonus and conservative handling of ties.

For each decision let $m$ be the size of its reference comparison and $k=\alpha m$ the integer capacity. Use the pooled grid ($m=400^2$) for any effect, and the observed row ($m=400$) for history. For a decision supported by the designs of both panels, keep an existing exclusion when its rank counting all ties is at most $k-1$. Also allow exclusion when $E\ge m$. Require exclusion of no influence before reporting history. The probability estimates are identical to the registered likelihood method.

For a decision with no informative B comparison, use the entire budget for the registered test. With no relevant A comparison, use only the original B test. Availability is determined by exogenous design alone. Never reallocate after numerical failure. The rule accepts no tuning parameter besides the original error budget and reference size.

**Guarantee.** Under the exchangeability assumptions of the reference test, the probability of retaining a false exclusion is at most $(k-1)/m$. Markov's inequality bounds the other route by $1/m$. Their union is bounded by $\alpha$ even though both use B. Under N any mistake requires the first rejection. Under C any mistake requires the second. Under H neither can wrongly exclude H. The probability of any wrong exclusion is therefore at most $\alpha=0.025$ per prespecified query, in the statistical experiment including the random reference comparison. A fixed pseudorandom replay is for reproducibility. This is not a bound conditional on an arbitrary bad realization of the grid.

**Preservation.** Every original influence decision of rank at most 3,999 survives. Every original history decision survives unless its influence rank is 4,000 or its history rank is 10. This pointwise guarantee does not imply a bound on the percentage of power lost. Responses under an alternative need not be uniform over ranks. The likelihood cutoff on a fully supported first test is 160,000, so this rule favors a very strong training signal. Never choose the procedure retrospectively.

## Locked comparison

Use an independent replication from the same four-family transfer population with seed 868190517 and the same 12 three-class blocks per family and design, 1,152 systems. This last experiment tests a policy under a known design distribution. It does not establish transfer to a new family. Commit source and rule before simulation, forecasts before B and decisions before labels. The three tests share the same models, inputs and error budget. No further tuning.

The primary endpoints are gains in true detection against the independent ordered test for (1) any influence among C and H and (2) history among H. Use all designs with a current comparison in B, including genuinely silent mechanisms and step designs. Report step designs separately because they lack the B return to a common level. Use paired, stratified bootstrap intervals as in [the original plan](PHASE_C_PROBABILITY_PLAN.md), two-sided 97.5% for each endpoint, seed 20261225, 20,000 draws. Summarize original exclusions lost, wrong exclusions, gains by design and the prespecified weak-gain comparison. Report the full-likelihood rule alongside. No pooling of evidence or outcomes across the three studies.
