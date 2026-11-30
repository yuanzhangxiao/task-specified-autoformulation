# Learning when to check an equation, fit it, or stop

The constructor can learn the probability that a computation will be useful from paired runs on separate development tasks. A second sample of tasks decides whether to adopt the resulting policy. This lets us give a performance guarantee even when the probabilities used inside the dynamic program are wrong. The guarantee concerns a declared population, objective, and reference policy.

## Three decisions with different evidence

| Decision | Evidence and consequence |
| --- | --- |
| Rule out a family | Require a mathematical contradiction between the family and training observations under the declared measurement tolerance. The learned probability of finding one can change the order in which checks run. Only a witnessed contradiction licenses exclusion. |
| Fit another family | Use observations available so far to predict the possible outcomes of the fit and the risk of the model we could return after seeing its selection score. Buy the fit when that expected reduction in loss, including the value of later actions, exceeds its price. |
| Stop | Return a qualified model already fitted or abstain. Choose stopping when every affordable computation has expected loss plus future cost at least as high. Make this choice with training-selection evidence. Score forecasts after choices are frozen. |

The optimum of the Bellman recursion is conditional on its outcome model. We use a separate guarantee for deploying a policy computed with an *estimated* outcome model. [Bellman recursion, proof and solver](PHASE_C_EVIDENCE_DECISION_PROBLEM.md)

## Algorithm

1. **Register the decision problem.** Fix candidate families, allowed computations, resource budget, returned observations, forecast loss, abstention loss, reference policy, compute-price interval and calibration size. Measure incremental check and fit times on the deployment class of hardware. If the budget actually buys reserved evaluations, count those instead. The exchange rate between computation and scientific error is a design choice.
2. **Collect paired development receipts.** For each independent ODE identification task, perform the registered checks and fits for all candidates. Record check outcomes, fit qualifications, scores on separate selection events, forecast losses on other events, and compute. Several events from the same task share parameters and belong in one receipt.
3. **Estimate joint outcomes.** Group development receipts by information available before the first action. Count their joint check and fit outcomes. Estimate terminal forecast risk within each joint outcome from development forecast events. Add a small, declared base measure for unseen outcomes. After an action, the Bellman solver conditions those joint counts on the result it has observed. This preserves correlations between candidates and can use a cheap check to update the value of another fit.
4. **Freeze the candidate policies.** Run the finite dynamic program for each stratum. Record the development provenance, observations accessible at each action, hard budget, and price used to make decisions. A fixed reference can exploit the same mathematical checks.
5. **Compare on fresh paired tasks.** Replay each frozen policy seeing only its paid evidence. Evaluate its returned model on that task's separate forecast events. Include abstentions. Use the paired confidence rule below to deploy a challenger or keep the reference.
6. **Audit.** Evaluate the frozen choice on another disjoint collection. Report forecast loss, abstentions, checks, fits and the combined objective separately. A smaller combined loss can come from cheaper computation despite worse forecasts.

With a small candidate menu the development phase can purchase every outcome once and replay many policies on identical tasks. This is a full-information experiment. Expansion to large menus would require paying for more counterfactuals, restricting the menu, or designing a sampling policy that accounts for missing outcomes. Deployment data containing only successful or selected fits cannot directly supply these paired estimates.

## Guarantee and assumptions

For each task let the capped forecast loss be $L$ and computation be $C$. For a frozen challenger $j$ and reference $0$, compare the paired difference

$$D_j(p)=(L_j-L_0)+p(C_j-C_0).$$

Assume calibration tasks are independent draws from the deployment population, all policies and the sample size were frozen beforehand, and every paired outcome is present. Assume $0\le L\le L_{\max}$ and $0\le C\le C_{\max}$ on future tasks. Then $|D_j(p)|\le M_p=L_{\max}+p C_{\max}$. With $J$ challengers and $E$ distinct price endpoints, allocate $\alpha=\delta/(2JE)$ to each of two bounds per endpoint for $n\ge2$. A one-sided upper bound on the expectation is the paired mean plus $M_p\sqrt{2\log(1/\alpha)/n}$. A second uses the sample variance and can be much tighter when paired performance is similar. The implementation takes the smaller simultaneous upper bound. For one observation it uses the range bound alone. [Variance-sensitive bound, Theorem 4](https://arxiv.org/pdf/0907.3740)

Adopt a challenger only when its upper bound is strictly negative at both price endpoints. For each fixed policy the expected difference is affine in price. On the simultaneous confidence event the inequality holds at every intermediate price. Consequently the probability of adopting a policy with worse expected priced loss than the reference anywhere in the interval is at most $\delta$. This remains true if the DP probability estimates are inaccurate. The comparison requires the same fixed actions when repricing the policies. Reoptimizing at new prices introduces new policies. The guarantee is about population expectations and allows individual tasks to get worse. It gives no finite-sample certificate of global optimality among all possible policies. High-confidence policy improvement has also been studied for logged RL trajectories. Here all arms can be evaluated on each calibration task, so direct paired estimates suffice. [Thomas, Theocharous and Ghavamzadeh](https://proceedings.mlr.press/v37/thomas15.html)

The range bound has radius of order $M_p\sqrt{\log(JE/\delta)/n}$. Resolving a useful margin $\epsilon$ therefore takes on the order of $(M_p/\epsilon)^2\log(JE/\delta)$ independent tasks in the worst case. Small paired variance can reduce the required sample. The calibration calculation takes $O(nJE)$ work. The earlier dynamic program still pays for reachable action histories and their possible outcomes. Large numbers of ODE families affect that planning and data-collection cost. Calibration certifies a fixed policy whether its design used exact planning, shallow lookahead or a hand-written rule.

## Independent experiment

Each task draws a rate $k$ and a true equation from $\dot x=-k x^p$ with $p=1,3/2,5/4$ at probabilities 0.45, 0.45 and 0.10. Both candidate powers (1 and 3/2) can thus be wrong. A task has three fitting events, four model-selection events, and four forecast events. Initial values are exact and later measurements have independent bounded error of at most 0.007. Each candidate shares one unknown coefficient across events. Inverting the solution at each observed value with tolerance 0.015 gives a feasible coefficient interval. Empty intersection rejects the family. Otherwise 48 trial coefficients in the feasible interval compete on fitting error.

Half the acquisition designs have a broad range of starting levels and longer fitting events. The others have similar starting levels and shorter fitting events. The conditional policy sees whether the ratio of largest to smallest observed fitting initial value reaches two. It has no access to the true power or rate. Duration and level range vary together, so this study does not identify which of the two alone explains the effect.

We trained two decision policies on 1,024 independent tasks. One pooled all tasks. The other estimated separate joint outcomes for the two acquisition designs. Both used one total pseudo-observation spread over 25 possible pairs of fit outcomes and used four bins for successful selection scores. The reference checked both families, fitted every survivor, and selected by its exact selection NMSE. Each explicit check cost one unit. A fit reserved 49 units for its qualification and the 48 trial coefficients, including when qualification immediately failed. Fit charges were fixed even after a preceding check. The hard cap was 100 units per task. The decision price was 0.075 capped-loss units per fit reservation. The confidence rule assessed prices from 0.05 to 0.10. These are reserved-budget results. The benchmark CPU measurements below are a separate experiment.

The 8,192 fresh calibration tasks certified both candidate policies against the reference. For the conditional policy the simultaneous 95% upper bounds on excess loss were **−0.01393** at price 0.05 and **−0.03930** at price 0.10. Its less favorable endpoint still guaranteed an expected improvement of at least 0.01393 throughout the interval under the registered population. The policy with the stronger worst-endpoint bound was chosen. The procedure did not test a direct superiority claim between the two challengers.

| Policy on 1,024 fresh audit tasks | Standalone checks | Fits requested | Abstentions | Mean forecast loss | Mean loss plus priced compute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen both, fit every survivor | 2,048 | 1,507 | 50 | 0.04953 | 0.16297 |
| Dynamic program, pooled probabilities | 1,322 | 975 | 50 | 0.05719 | 0.13058 |
| Dynamic program, probabilities conditional on measurement design | 736 | 975 | 50 | 0.05719 | 0.12970 |

Forecast loss is NMSE capped at one, with loss one for an abstention. Each row averages over all tasks. Among the same 974 tasks on which models were returned, mean uncapped forecast NMSE was **0.000739** for fitting every survivor and **0.008795** for both dynamic programs. Including abstentions obscures the size of this forecast difference. The conditional policy saved **532 fit requests** (35.3%) and increased mean forecast loss by **0.00766**. Its combined loss decreased by 20.4% at the decision price. The two dynamic programs returned the same models and abstentions across the audit. The additional value of conditioning here was in avoiding 586 explicit checks. All 532 fit requests saved against the reference came from the narrow-design tasks. The extra fits purchased by the reference improved forecasts on those tasks.

The conditional policy checked the linear family first on the wide design and fitted the three-halves power directly on the narrow design. Among 491 wide audit tasks, the linear check rejected in 244 (49.7%), compared with the estimated 53.4%. Among 533 narrow tasks it rejected in zero, compared with an estimate of 0.10%. The mean squared probability error (Brier score) improved from 0.1825 pooled to 0.1205 with context. For predicting whether another fit could reduce forecast loss by more than its price, the first fit's own selection bin was more informative. Once the simple fit failed, switching to the second family yielded such a gain in 194/244 audit tasks. After a top-bin simple fit, it did so in 0/473. Additional conditioning on the acquisition design changed Brier from 0.05530 to 0.05555 for that question. Forecast outcomes for these diagnostics were read only in retrospective evaluation.

## What transfers to the actual benchmarks?

On 20 original-budget CPU refits, standalone T2 and basin checks cost roughly 0.86–1.48% of one fit plus its selection forecast. The percentages refer to a check that could cancel an otherwise planned fit. Outcomes from the archived folds reuse the same trajectories. Treating them as independent calibration tasks would overstate confidence. These data support adopting equivalent faster implementations of the checks under their premises. The synthetic calibration supports its stated recession population. A prospective T2 or multi-benchmark comparison still needs a declared deployment population and independent task-level replication. When forecast accuracy has priority, predeclare a separate maximum tolerable forecast-loss increase and test that bound alongside computational savings. [Benchmark timing and certificate evidence](PHASE_C_EVIDENCE_SCREEN_COSTS.md)

## Reproduction

With the project Python environment active, run the following from the checkout. Source identities, generated task batches, decisions, calibration and audit results are stored under the output directory. Official benchmark validation and test sets are outside this experiment.

~~~bash
python -m scripts.measure_evidence_action_costs
python -m scripts.compare_basin_screen_costs
python -m scripts.screen_evidence_incrementally
python -m scripts.calibrate_evidence_decisions
python -m scripts.report_certified_evidence_decisions
~~~

[Review report](../output/decision-guarantees-20261129/REPORT.html) · [Synthetic receipts and summary](../output/decision-guarantees-20261129/synthetic/summary.json)

The [accuracy-constrained comparison](PHASE_C_ACCURACY_CONSTRAINED_STOPPING.md) tests how many fits can be saved at an explicitly bounded increase in uncapped mean forecast NMSE.
