# Which requirements can the data distinguish?

18 December 2026 · [Experiment report](../output/joint-mechanism-evidence-20261218/verified/REPORT.html) · [Earlier fitted-ODE comparison](PHASE_C_FITTED_SPECIFICATION_EVIDENCE.md)

**Two different questions.** A mechanism can be present even when the available measurements cannot distinguish it from a competing explanation. So ask first what would change in the measurements, then how well the competing predictions agree with the observations. Never turn a lack of distinguishing variation into evidence of absence.

The [follow-up diagnosis and controlled experiments](PHASE_C_SPECIFICATION_DIAGNOSIS.md) distinguish challenges to a specification from missing equation families and limitations of the observation schedule.

## One distribution over models

Let $j$ index an equation structure and a parameter setting, including the treatment of latent initials. An uncertain parameter can instead be integrated inside the likelihood. Let $h_i(j)$ be whether scientific statement $i$ holds in that model. For a negative statement use the complement. Input availability, data access rules and scoring procedures are outside this calculation. Silence about a mechanism allows either value.

With weights $\pi_j$ before seeing the assessment observations $Y$, and predictive likelihoods $L_j(Y)$ on the **same observations**, compute

$$
w_j=\frac{\pi_j L_j(Y)}{\sum_k\pi_k L_k(Y)},\qquad
p_i=\sum_j w_j h_i(j),\qquad
p_{\rm all}=\sum_j w_j\prod_i h_i(j).
$$

This is [Bayesian model averaging](https://doi.org/10.1214/ss/1009212519) for indicator functions. Once weights have been computed, any Boolean question can be evaluated by filtering the same rows. For example, sum weights of models with at least one requested route, or with exactly one incorrect claim. If a saturating memory entails memory, the probability of both is the probability of saturating memory. Multiplying marginal probabilities would count the memory requirement twice. The conjunction concerns the truth of the supplied claims. It does not imply the specification is complete.

* **Marginal evidence** for $H_i$ averages over the other requirements. Compute the Bayes factor by dividing posterior odds by starting odds. With pre-specified statement reliability, incorporate the statement in the starting weights once.
* **Conditional evidence** asks how much $H_i$ helps when all other typed requirements hold. Restrict the same table to those rows before computing both odds. There may be no alternative. If a meal-to-glucose path is required, a rival satisfying that path while entirely ignoring meals is impossible.
* **Missing support** in a finite search is reported separately. Absence of a rival from our search does not establish logical impossibility. If the two classes have the same predictive mixture, the Bayes factor is 1 and the starting odds stand. If different members of a class can substitute for one another, the mixture can still depend on prior weights. Different likelihood ratios computed on separate projections of the same data cannot be multiplied into a joint answer.

### Why study the distinguishable response?

Suppose $P_1,P_0$ are the predictive distributions for the two classes, given all the information available before the assessment. The expected log Bayes factor under $P_1$ is $\mathrm{KL}(P_1\Vert P_0)$ and under $P_0$ it is $-\mathrm{KL}(P_0\Vert P_1)$. This follows by integrating the log density ratio. If the distributions coincide, no classifier using those measurements can separate them better than the starting odds permit. Matching one pair of forecasts alone does not establish equality of the class distributions.

There is a corresponding probability accuracy result. For a binary truth $H$ let $p$ be the starting probability and $p'$ the updated probability. The [binary Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) averages $(p-H)^2$. Under the correct probability model, conditionally on the starting information,

$$
\mathbb E[(H-p)^2-(H-p')^2]=\mathbb E[(p'-p)^2]\ge0.
$$

Expand the square and condition on the observed data. The cross term vanishes since $\mathbb E[H-p'\mid Y]=0$. This guarantees improvement on average when probabilities move under a correct model. It does not promise that every false statement loses probability on every draw. The Brier score requires known truth. It is available for the controls, not for unknown scientific claims in the archived fits.

### An automatic check for a proposed missing family

Whiten the prespecified predictions for both events under the known error covariance. Choose a reference prediction $a$ from the restricted family. Let $V$ span the differences of restricted predictions from $a$. Subtract their projection onto $V$ from each proposed alternative difference. An orthonormal basis $Q$ of the remaining directions is computed by singular value decomposition. For whitened data $Y$ use

$$
T=\|Q^\top(Y-a)\|^2.
$$

For any null mean in $a+V$ and standard Gaussian noise, the projected mean vanishes and projected noise has identity covariance. Thus $T$ has a chi-square distribution with $\mathrm{rank}(Q)$ degrees of freedom. Under a fixed alternative, its noncentrality is the squared norm of the projected mean change. If there are zero directions, this check abstains. Affine extrapolation of the restricted models can discard information. More powerful tests can exist. The check needs a rival proposed independently of these outcomes. It cannot discover an arbitrary unknown family on its own. The simulation uses both events because the families and error law were fixed before either was generated.

## Controls with known truth

We drew 6,000 systems from 27 combinations of the following equations and parameters.

$$
\dot x=k(f(u)-x),\quad x(0)=0,\qquad y=d\,u+g\,x+\epsilon,\qquad
f(u)\in\{u,2u/(1+u)\}.
$$

An immediate response and a memory response each have independent prior probability 0.5. Active gains are 0.5 or 1. For active memory, $k$ is 0.5 or 1.5 and both drive functions are equally probable. Absent terms have no rate or form to duplicate. Each system receives three binary assertions about immediate response, memory and saturating memory. Each assertion is independently flipped with probability 0.2 given the truth. The inference model knows these error rates. Each event has 65 samples from 0 to 8 with a square pulse from 1 to 4. Noise has SD 0.35, exponential correlation length 0.5 and independent draws across events. The same coefficients apply in both events.

The first pulse has height 1. The linear and saturating drives agree everywhere on that schedule. Twelve pairs differing in form alone retained their relative odds to within $2.5\times10^{-14}$ in log odds. A second pulse of height 3 separates all twelve at their matched coefficients. A saturating response can still mimic a different linear gain on that event alone. This is why the two events need a common model.

Using 10% probability or less as an illustrative flag gave the following results.

| Unit | Flagged when wrong | Flagged when correct |
|---|---:|---:|
| Individual assertion | 2,973 / 3,474 (85.6%) | 15 / 14,526 (0.10%) |
| Whole specification | 2,584 / 2,850 (90.7%) | 7 / 3,150 (0.22%) |
| Whole specification, excluding contradictory statements | 1,855 / 2,121 (87.5%) | 7 / 3,150 (0.22%) |

Of the 2,850 wrong specifications, 729 denied memory while requiring saturating memory. They were impossible by definition. The third row measures performance after excluding that shortcut. The individual Brier score fell from 0.1378 with statements alone to 0.0558 after the first event and 0.0153 after both. The whole-specification score fell from 0.2028 to 0.0233. Multiplying the three marginal probabilities instead gave 0.0246 after both events.

**Omission challenge.** We removed every saturating variant. Among 1,481 truly saturating cases, the restricted analysis assigned at least 90% probability to one wrong model in 1,050 cases. In 987 cases this coincided with passing a last-event residual check. A high relative probability within a limited set can be misleading.

| Check at nominal 5% | Detection among 1,481 omitted cases | Flags among 4,519 in-family cases |
|---|---:|---:|
| Best restricted residual on event B | 97 (6.5%) | 232 (5.1%) |
| Best restricted residual on A and B jointly | 126 (8.5%) | 229 (5.1%) |
| Two distinguishing directions on A and B | 371 (25.1%) | 212 (4.7%) |

For the overall residual tests, the best squared residual cannot exceed that of the true member when present. This gives a conservative test against the appropriate chi-square threshold. The targeted test had the advantage of knowing which alternative to check. It still missed three quarters of the affected cases.

## Automatic rivals for archived fitted equations

The same code visited all 20 omitted-training splits from the December 17 archive. There were 13 selected fits and seven abstentions. The latter received no statistical assessment. The analysis is retrospective, since earlier results informed development. No validation or test data were used.

1. Read the existing interpreted input and path requirements, graph, initializers, formula and fitted coefficients. A claim about input use here means an active route in the ongoing equations to some target, conditional on supplied auxiliary signals. A delayed route must contain a differential state internal to a simple path. A cycle from the endpoint back to itself cannot establish that route. Physical attribution and signed, quantitative or conservation claims require additional tests.
2. Derive reference levels from median initial values on the fitting events. For a removed input, substitute its reference into every equation and initializer. For a specified path cut the final incoming edges transmitting the source. Where several such edges carry a common supplied signal, remove it at the source instead. For one mediating state with a single-driver initial map, also try using that map on the current driver at the endpoint. Keep the other uses of the state. This creates a memoryless competitor for that route.
3. Enumerate combinations up to 256 per fold. Validate the restricted equations, collapse matching syntax and initializer records, and recompute dependencies at the fitted coefficients after each combination. A removal can change several claims at once. The implementation rejects unsupported overlapping cuts or an excessive search explicitly. The current generator starts from admitted graphs. It cannot yet introduce a completely missing mechanism.
4. Freeze rivals before scoring the omitted training targets. Replay the full nonlinear systems from initial readings and supplied signals on two integration grids. Reproduce the original forecast exactly. Preserve shared coefficients, including those in feedback equations. The competitors are diagnostic hypotheses only. The analysis does not refit all dynamics, promote new models or change mechanism enforcement.
5. Assign equal mass to each attainable pattern of true and false graph claims, divided equally among variants with that pattern. Score every model on the same post-initial observations. Remove one common output offset across events and integrate a positive observation gain per target using the [previous Gaussian integral](PHASE_C_FITTED_SPECIFICATION_EVIDENCE.md). The example uses SD 0.25 of the training scale, correlation length 0.05 of each event duration and gain centered at 1 with spread 0.25. Sensitivity covers SD fractions 0.1, 0.25 and 0.5, length fractions 0.05 and 0.2 and gain spreads 0 and 0.25. These settings are illustrative. States observed at the start are conditioned on. Within each setting, output errors and events are independent after accounting for the stated temporal correlation.

The run produced 116 models including the originals, with 37 claim comparisons. Seven had identical predictive mixtures on the sampled design up to shared offsets. The remaining comparisons are conditional on the represented rivals. They are not calibrated probabilities of scientific truth. The smooth benchmark errors were much smaller than the example noise model anticipates. The best squared residual per degree of freedom was below 0.04 in every assessed fold. No model adequacy claim follows from a small relative error or a large factor. Overlapping folds are reported separately.

**T2-easy illustrates why to ask both questions.** The fitting phase had already selected its equations using 12 events. The rival generator produced 36 models with 24 claim patterns and nine distinct forecast records on four other training events. In this set, meal use somewhere in the model was strongly supported. The marginal factor for a path from meal to glucose was about 1.99. But holding the other four claims true, a model could keep the meal response through insulin without that glucose path. The conditional factor for the glucose path was **0.994**, ranging from 0.893 to 0.998. The two predictions were barely distinguishable under these assumptions. The weak result does not refute the public requirement. The delayed insulin-to-disposal route was favored throughout this limited comparison. Administered insulin and the supplied constant disposal component each had factor 1. The four events cannot resolve their use.

The reactor and basin results concern use of external inputs. Their broader balance statements remain outside this implementation. Each unresolved statement is preserved for review. There is no probability for the complete natural-language task. A further experiment should predeclare more flexible competing dynamics and the discrepancy model before outcomes are seen.

## Reproduction

Activate the project environment. The first command after setting the environment runs the known-truth controls independently. The second analysis additionally requires the two local archives. Repeating a command resumes from sealed checkpoints. Use a fresh directory if the software or inputs change.

~~~bash
export PYTHONPATH=src:. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.run_joint_mechanisms --root output/joint-controls
root=output/joint-mechanism-evidence-20261218/verified
python -m scripts.run_joint_mechanisms --root "$root" \
  --revised output/compensation-rehearsal-20261217/verified \
  --source output/protected-rehearsal-20261217/rehearsal
python -m scripts.report_joint_mechanisms --root "$root"
~~~
