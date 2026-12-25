# What can we conclude about a model or a requirement?

25 December 2026 · [Forecasting method](PHASE_C_FORMAL_FREEZE.md) · [Statistical method](PHASE_C_PROBABILITY_METHOD.md) · [Noise controls](PHASE_C_BENCHMARK_NOISE.md)

**Several equations can make the same prediction about an intervention. We can sometimes judge that prediction much more confidently than we can choose the equation.** A good report should keep those two judgments separate.

## One intervention, three questions

Suppose we ask whether changing administered insulin can change plasma glucose $G_p$. Start the runs identically, change the dose schedule, and hold other independently controlled inputs fixed.

1. **Does the graph obey the specification?** A graph check can verify a required path. A present path can have zero net effect, for instance if two terms cancel. This is compliance.
2. **Could an adequate model omit every route from this input to this output?** A reliable difference between matched runs rules that out under common parameters and preparation. Differences after the dose rates agree again also call for memory of some kind. A measured state can hold that memory.
3. **Did the experiment identify the route?** The total response alone does not distinguish a direct term from a pathway through other states. Additional measurements or interventions could distinguish them.

The [actual T2 task](../configs/phase_c_formal_tasks_v1.json) requires use of both external inputs. It specifies a meal-to-glucose pathway and a delayed role for **plasma insulin** in glucose disposal. It leaves the entry point of **administered insulin** open. An administered-insulin-to-glucose effect is an example of a testable hypothesis. It need not be explicitly required for the evidence to be useful. If other supplied trajectories also change, attribution requires care. Holding a downstream mediator fixed changes the scientific question.

## What the software returns today

| Object | Available | Interpretation |
|---|---|---|
| A forecast for a task | The frozen method recommends one fitted model per presentation. It retains an ordered sequence of backups for numerical failures. It records structural checks, predictions and diagnostics. | Report the equations, assumptions, constraint checks, failures and held-out errors. A backup has an operational role. It need not represent a distinct scientific hypothesis. |
| Several explanations | A separate scalar assessment searches for rival graphs with the queried restriction set aside. Other declared background rules stay in force. It stores equations and fitting diagnostics for the alternatives. | Rivals can violate the clause under examination. That is necessary to test whether the data support it. A physical interpretation of every hidden state is still open. |
| Confidence in an equation | An [earlier comparison](../scripts/constructed_assessment/review.py) computes relative posterior weights within a finite list of fitted graphs, subject to diagnostic checks. | Even the largest weight can be misleading if every proposed equation is inadequate. There is no calibrated probability that a particular recommended ODE is the true physical model. |
| Confidence in a claim | The [registered procedure](../scripts/probabilistic_assessment/registered.py) reports probabilities for three response behaviors, a separate decision, response size bounds and warnings. An independent procedure is available for a question chosen after observing training results. | The probabilities depend on the priors, model predictions, design and error assumptions. A formal challenge has a separate error guarantee. |
| Confidence in the whole specification | The method can point to a contradicted clause, unresolved questions and possible additions. | Multiple claims can share measurements and mechanisms. A coherent joint model would be needed to turn their dependence into one posterior probability. Multiplying the separate scores would generally give the wrong answer. |

These components currently run under different contracts. The 28 frozen forecasting tasks lack the measurement-error declarations needed for the probabilistic procedure. There is no end-to-end probabilistic verdict for those tasks.

## The probability belongs to a behavior

Let $p_N,p_C,p_H$ denote probabilities of **no effect**, an effect **only from the current value**, and an effect **from the input's history**, respectively. H allows an immediate component as well. C can retain memory of other inputs.

| Claim about this input and output | Conditional probability | What an experiment can change |
|---|---:|---|
| An effect is required | $p_C+p_H$ | Evidence can support retaining it. A quiet experiment alone cannot disprove it. |
| An effect is forbidden | $p_N$ | A reliable response can challenge the prohibition. |
| An effect is required and only the current value matters | $p_C$ | A reliable response after the values agree can challenge the restriction. |
| Only memory is forbidden, with zero effect allowed | $p_N+p_C$ | Same memory test, different probability. |
| The specification is silent | No truth value for an omitted clause | Use $p_C+p_H$ to prioritize a possible addition. |
| The wording allows several readings | Report the alternatives | List which consequences the data can distinguish. The author's intended meaning is a separate question. |

The model search matters because the fitted graphs predict **when and how much** the outputs should separate. The statistical method allows responses outside those predicted shapes as well. For a registered question the formal rule first asks whether no effect can be excluded, then whether no memory can be excluded. Under the [stated assumptions](PHASE_C_PROBABILITY_METHOD.md) the probability of any incorrect exclusion in this ordered test is at most 2.5% per prespecified question. That bound does not apply to an unlimited search over input–output pairs or to posterior misclassification. An unresolved decision preserves the wording provisionally and carries forward the uncertainty.

In the [previous study](PHASE_C_PROBABILITY_RESULTS.md), “false memory detections under C” meant that 6 of the 336 informative current-only systems triggered the memory test. Those six cases counted a real immediate response as evidence of persistence. This is a rate *among current-only systems*. It answers a different question from how many reported memory detections were wrong.

## Example with actual candidate equations

In the [sensor experiment](PHASE_C_BENCHMARK_NOISE.md), take the first repeat of the weak-memory experiment at measurement SD 0.05 V. The algorithm retained three graphs per class. The table shows the first retained graph in each. All three use the same background command $w$. Write $U=u/0.96$, $W=w/0.70$, $F_r(s)(0)=0$, and

$$
\frac{d F_r(s)}{dt}=\frac r8\big(s-F_r(s)\big)\quad(r>0),\qquad
\frac{d F_0(s)}{dt}=\frac{s}{8}.
$$

These operators abbreviate the fitted first-order equations. Both inputs start at zero. Coefficients below are rounded. RMSE uses the unrounded equations and all post-start readings in volts.

| Behavioral hypothesis | Selected example from the graph search | Training A RMSE | Independent B RMSE |
|---|---|---:|---:|
| N. Only the other input matters | $y=0.58271F_4(W)+0.26032F_{16}(W)-0.15089F_0(W)$ | 0.05086 | 0.04944 |
| C. The pulse acts immediately | $y=0.02032U+0.37650F_4(W)+0.34815F_{16}(W)$ | 0.05228 | 0.05098 |
| H. The pulse acts through a decaying state | $y=0.02616F_4(U)+0.38226F_4(W)+0.34383F_{16}(W)$ | 0.05236 | 0.05076 |

The actual simulator had memory, $\dot y=w+0.02u-y$. The graph that ignored $u$ had the smallest error among these three on both panels. The posterior assigned 91.73% to N, 7.67% to C and 0.60% to H. The 95% bounds for the larger measured response size were 0 to 0.03181 V, spanning the 0.01 V practical threshold. **The formal decision remained unresolved.** This is a concrete reason to show the size bounds and the decision alongside the probabilities. Giving N a 91.73% probability of being the true equation would be an error.

At SD 0.01 V the first repeat of the same weak response put 98.36% on H and challenged the current-only restriction. Independent random errors differ across conditions. The [repeated experiment](PHASE_C_BENCHMARK_NOISE_RESULTS.md) gives a more useful comparison than these two examples alone.

## Recommended final output

- **For each distinguishable model**, show the fitted equations, a short statement of the hypothesis, the predictions that would distinguish it from rivals, constraints satisfied, forecast errors and warnings. Group practically indistinguishable explanations. Label any relative model weights with the candidate set, prior and evidence used.
- **For each testable requirement**, show the permitted behaviors, conditional probabilities, intervention evidence, effect size interval, decision and suggested revision or measurement. Keep incompatible or untested clauses visible.
- **For the full task**, report which clauses are contradicted, provisionally retained, missing or unresolved. One decisive contradiction is enough to challenge a conjunction. Lack of a contradiction does not certify the whole task.

This last format is a recommendation for integration. The worked example uses the existing assessment records and independent replay of their fitted equations.
