# Prospective replication for questions fixed before training

25 December 2026. This is a follow-up to the [initial panel](PHASE_C_PROBABILITY_PLAN.md). Its outcomes informed this new hypothesis. They will not count as replication evidence.

## Motivation and rule

In 461 initial cases with two types of comparison and no formal exclusion, a probability based on the independent panel B alone barely ranked effects above chance. A preplanned secondary estimator used direction-free evidence from the training experiments A in addition to B. It assigned at least 95% probability of influence to 51 of those cases. All 51 had a real effect and strong training inputs followed by weak B inputs. Including A made the three-class score worse on weak-gain and unexcited systems. We now test the full tradeoff on new laws.

Fix the question, all exogenous schedules, prior, alternative mixtures and error budget before observing A. There is no choice between methods after observing responses. For A use only isotropic alternatives and the silence component. For B use the original conditional model with directions estimated from A. For each block multiply the marginal likelihood ratios on A and B. Denote the products for differing current inputs and for differing histories at the same current value by $X,Z$. A missing block contributes one. Compute

$$
p(N,C,H)\ \propto\ (\pi_N,\pi_C X,\pi_H XZ),\qquad
E_N=X\frac{\pi_C+\pi_H Z}{\pi_C+\pi_H},\qquad E_Z=Z.
$$

Exclude N when $E_N\ge40$, then exclude C only if $E_Z\ge40$ too. This is an alternative to the existing B-only ordered test. Their decisions must never be combined by taking the more favorable answer. Retain every class if both panels lack informative comparisons. Withhold unsupported history splits. See the [implementation](../scripts/probabilistic_assessment/sequential.py).

Under N the matched noise contrasts are independent standard normals. The two ratios have mean one, including their product, first under the law of B given A and then marginally on A. Hence $E_N$ has expectation one. Under C the equal-current history contrast alone still has the standard normal law, so $E_Z$ has expectation one whatever the current response. Markov's inequality and the order of the two tests bound the chance of excluding the true class by 0.025 for one prespecified question. The argument requires the specified null observation laws. No assumption that an alternative graph is correct enters the bound. Magnitudes still concern B alone. Posterior probabilities remain prior-dependent.

## Evaluation before opening the four new laws

* Use [four nonlinear families](../scripts/probability_challenge/transfer.py) with transient, bounded accumulated, thresholded and adaptive responses. Use the same seven designs as before plus a weak training intervention followed by a strong assessment intervention. Each family and design has 12 independent blocks, each with N, C and H, totaling 1,152 cases. The families are new to this comparison, with related mathematical operations. This remains an investigator-designed stress test.
* Keep priors, observation law, graph search, fitting, budgets, nominal size, and measurement split unchanged. No public benchmark data, simulation parameters or private labels enter model selection. Lock the generator and analysis before generating the panel, the graph bank before releasing B, and both sets of probabilities and decisions before releasing the labels. Replay each stage before advancing.
* Primary contrast 1 is the change in three-class Brier loss, registered A+B minus B-only graph probabilities, on all cases with both B comparison types. Primary contrast 2 is the change in detection rate for influence, registered e-test minus existing B-only ordered test, over all true C and H cases with a current comparison on B, including silent mechanisms. Negative favors A+B for loss. Positive favors A+B for detection.
* Use the [same stratified block bootstrap](../scripts/probability_challenge/metrics.py) with paired design blocks, 20,000 draws, seed 20261225 and two two-sided 97.5% percentile intervals. Summarize errors under N and C, history detections, strong probability errors and results per regime. The prospective estimates are conditional on this design distribution. No model tuning or new draws in response to the results.
* The separate single-question [CLI](../scripts/probabilistic_assessment/registered.py) requires a design digest before receiving training responses. For a hypothesis suggested by fitting, retain the [independent-only procedure](../scripts/probabilistic_assessment/__main__.py). Do not retroactively declare a question fixed.

The two analyses are internal, staged simulations with one research group controlling generation and evaluation. They are separate from the official forecast results.
