# Forecast accuracy with multiple equation families and adaptive revision

A guarantee can cover the complete search procedure for any finite number of candidate families. This includes a procedure that revises an equation after examining a fitted trajectory. The sample size depends on how many competing **procedures** we choose among, the accuracy margins, and the variability and range of the forecast losses. Four equations considered within one procedure require one policy evaluation per task.

## The guarantee

Freeze a reference procedure and \(H\) challenger policies before calibration. Each policy sees permitted fitting and selection events, carries out a bounded sequence of checks, fits and revisions, then returns one model or abstains. Freeze the evaluation rule, including a rule for missing or flat peaks. Keep assessment events hidden until every policy's model choice has been recorded. A policy may use independent random seeds drawn according to its frozen specification.

Take \(n\) independent tasks from the intended deployment distribution, pairing the policies within each task. First suppose all policies return a model on exactly the same tasks by construction. Write \(R\) for this return condition and \(n_R\) for the number of observed returns. For each metric \(m=1,\ldots,M\), let \(L_{jm}\in[0,B_m]\) be the task-level assessment error for policy \(j\) on return. Let \(F_j\in[0,C]\) be its cost on every task. Costs can include failed fits. Define \(D_{jm}=L_{jm}-L_{0m}\) and \(S_j=F_0-F_j\), where 0 denotes the reference. Our requirements are

\[
\mathbb E[D_{jm}\mid R]\le\epsilon_m \quad\text{for every metric},\qquad
\mathbb E[S_j]>0.
\]

Set \(a=\log\!\big(H(M+1)/\delta\big)\). For \(n_R>0\) use

\[
U_{jm}=\overline D_{jm}+B_m\sqrt{2a/n_R},\qquad
A_j=\overline S_j-C\sqrt{2a/n}.
\]

With probability at least \(1-\delta\) over independent calibration, **every** conditional mean excess loss is at most its \(U_{jm}\) and **every** mean saving is at least its \(A_j\). Adopt a challenger if all its upper bounds meet their margins and its lower bound on savings is positive. Among qualifying policies select the greatest lower bound on savings. If none qualifies, retain the reference. With a fixed, equal-cost comparison the cost inequality can be omitted and the decision can be made on the declared forecast objectives.

**Proof.** Each paired difference in loss has width at most \(2B_m\). Conditional on \(n_R\), the returned outcomes are independent draws from the common conditional population. One-sided Hoeffding bounds each probability of understating excess loss by \(\exp(-a)\). Pairing can improve precision when using a variance-sensitive bound. The signed savings on all \(n\) tasks have width at most \(2C\), giving the same probability for overstating savings. A union bound over \(H(M+1)\) claims gives the result. No independence across policies or metrics is assumed. If \(n_R=0\), the data support no conditional forecast bound. [Hoeffding's original inequality](https://doi.org/10.1080/01621459.1963.10500830)

To achieve a loss confidence radius of at most \(r_m\), the displayed bound needs \(n_R\ge 2B_m^2 a/r_m^2\) common returns. This sufficient sample size can be conservative. The existing implementation uses three valid bounds with a confidence allowance for each and can be run at \(\delta/M\) for each metric followed by an intersection. Bounds protecting multiple accuracy margins on the same metric can be reused at every margin. If cheap and expensive actions are mixed, measure a common cost or give resources separate bounds. [Paired gate and independent calibration](PHASE_C_ACCURACY_CONSTRAINED_STOPPING.md)

## What changes under revision?

The policy fixes **how** a new family can be generated, what data the generator sees, its maximum budget, and how it picks a result. The new equation can depend on training residuals, the number of survivors can vary across tasks, and the mechanism can be represented by a new state. The theorem applies to the terminal outcome of that entire algorithm. It does not require probabilities for the intermediate actions. Learning a useful policy and certifying one are separate operations. Trying new policy designs in response to calibration outcomes requires fresh calibration or a bound covering the enlarged, predeclared set.

The number \(K\) of available families enters in the **cost**. An exhaustive fixed-menu calibration reference can require \(nK\) fits. If the reference enumerates all descendants of a branching rule up to a fixed depth, its cost can grow exponentially with depth. A feasible alternative is to compare against a specified equal-budget reference, such as spending every available fit on a prespecified diverse portfolio. The guarantee then compares with that portfolio. It does not establish closeness to the best possible ODE.

Revision can rescue a task on which the reference abstains, and the converse is possible. Empirically observing identical returns on a few tasks is insufficient to assume identical population coverage. Either construct a common fallback with a proof of common returns, or give every task an outcome. For example, preregister a bounded failure penalty, include it in the forecast objective, and separately bound the probability of returning an unusable model. A mismatch in return status cannot be dropped from the paired average. Overlapping rotations of one T2 training set also cannot serve as independent calibration tasks.

## T2 goals in physical units

Relative accuracy against a weak parent can leave peak timing poor under both policies. For the user's ultimate goal, prespecify **absolute** tolerances as well. On meal events measure peak-time error in minutes from the scheduled meal, the error in peak insulin rise above its pre-meal level in pmol/L, and the error in the late change in insulin over a declared window. Whole-trajectory NMSE over the public targets protects the broader prediction task. The meal window, scoring of boundary maxima and the penalty or separate failure outcome for a missing response must be frozen. A joint success indicator can require *all* tolerances on a task and a model return. It lies in \([0,1]\) even when raw NMSE has no established upper bound. A lower confidence bound on that success rate addresses how often a useful model is produced.

For an absolute error bounded by \(B_m\), a one-sided Hoeffding upper bound for its mean is \(\overline L_{jm}+B_m\sqrt{a/(2n_R)}\), with \(a\) updated for all claims. A peak-time error over a fixed observation horizon has a natural bound when missing events have a defined outcome. A bound on *raw* NMSE requires control of large predictions and small denominators, or another justified tail assumption. The largest sample NMSE cannot justify a population bound. Neither a small development cohort nor an example trajectory establishes absolute deployment accuracy.

One can also validate **one frozen model** on independent events drawn from a defined population of meal schedules. Even four successes in four independent events would give a one-sided exact 95% lower success bound of only \(0.05^{1/4}=0.473\), since the probability of four successes at success rate \(p\) is \(p^4\). This illustration assumes a single frozen claim and independent, representative events. It assesses future events for the same model. Reliability of a search procedure over new training datasets requires independent repetitions of that search.

## Reproducible four-family check

The finite synthetic population has 15 equally likely tasks. The candidates obey \(\dot x=-kx^p\) with \(p\in\{1,1.25,1.5,2\}\). True powers also include 1.75, so one fifth of tasks are misspecified. True rates are drawn from \(\{0.1,0.2,0.4\}\). Each candidate estimates its coefficient from a common initial value \(x(0)=1\) and its noiseless \(x(1)\). Compare forecasts on two selection initial values against observations and select the smallest selection NMSE. Two separate initial values, 0.5 and 2, yield the assessment NMSE and mean absolute endpoint error. The exhaustive reference fits all four equations. The stopping rule tries powers in the displayed order until selection NMSE is at most \(10^{-14}\) or the list is exhausted.

The population support is known. Observations and predictions stay in \([0,2]\), so endpoint absolute error is bounded by two. For \(t\le 0.5\), in the high-initial event \(x\ge4/3\) by comparison with \(\dot x=-0.5x^2\) while \(x\ge1\). In the low-initial event \(x\le0.5\). With equal weights for these events, the pooled forecast variance is at least \((4/3-1/2)^2/4\). Squared error is at most four. Their ratio is at most 23.04, so the calculation uses the conservative bound \(B=24\) on unclipped NMSE.

The calibration samples 262,144 independent draws **with replacement** from this defined population. Full enumeration gives the population means and a separate way to check the certificate. The two challengers and two metrics share a 5% error allocation. Limits are 0.001 excess mean NMSE and 0.01 excess endpoint MAE in the synthetic units. Upper bounds are rounded up and the lower bound is rounded down.

| Search rule | Exact fits saved per task | Exact extra NMSE | 95% upper bound | Exact extra endpoint MAE | 95% upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop on a selection match | 1.2 of 4 | 0 | 0.000629 | 0 | 0.0000524 |
| Always return the first fit | 3 of 4 | 0.012287 | 0.012941 | 0.042285 | 0.042731 |

The lower confidence bound on savings for the qualifying policy is 1.191 fits per task. Its exact 30% saving reflects how informative noiseless selection events are in this example. Every policy returns on every task. Repeated draws from this known synthetic population can check the method without implying comparable sample size, forecast accuracy or an accuracy certificate for T2.

~~~bash
.venv/bin/python -m scripts.check_multifamily_guarantee
~~~
