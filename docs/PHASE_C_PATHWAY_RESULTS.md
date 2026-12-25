# Can we identify which mechanism produced a delay?

Development study, 25 December 2026 · [Design](PHASE_C_PATHWAY_PLAN.md) · [Mathematics and assumptions](PHASE_C_PATHWAY_EVIDENCE.md)

**On T2-easy the history of plasma insulin gives a strikingly accurate description of measured disposal. On T2-hard the measurements compel some dynamics beyond a scalar response but leave the physical route open.** We can calculate a probability for a conjunction of requirements when we have a shared observation model and suitable alternatives. None of the 28 existing formal tasks has both prerequisites for such a probability. The numbers below keep these claims separate.

## 1. T2-easy exposes the loss

The named task asks for meal influence on plasma glucose and delayed action of plasma insulin on glucose disposal. The external insulin administration rate must enter the model somewhere. That last requirement specifies neither the rate's destination nor the physical interpretation of a delay.

Assume the supplied insulin-independent rate adds to the regulated component, $U=U_{ii}+D$. When $U$ is measured we can compute $D$. We compared

$$
D=q(a+bZ),\qquad q=1\ \text{or}\ q=X/(K+X).
$$

$Z$ could be an instantaneous measured variable, an exponentially weighted history of a variable other than plasma insulin, or a history of plasma insulin. A history obeys $\tau\dot Z=V-Z$. All three families could use any eligible current multiplier, including insulin. The algorithm chose the variables, $\tau,K,a,b$. We supplied the mathematical form and the three-way comparison. This was a follow-up after exploring a saturating response with Orion. It is subject to family selection on the same benchmark.

For each of 16 training events, select and estimate on the other 15. The omitted event supplies measured predictors through the current time, including other targets. Score its 300 post-start values, excluding $U$ from the predictors. Pool errors and divide by the measured variance of $U$ over the training panel including starts. These are **conditional reconstructions**. A forecast from just the external inputs would also have to predict the endogenous arguments.

| Training data and fit | Current variables | Another history | Insulin history |
|---|---:|---:|---:|
| Canonical, grid | 0.104720 | 0.023325 | 0.000001193 |
| Perturbed, grid | 0.070394 | 0.021487 | 0.000009801 |
| Canonical, continuous refinement | 0.104731 | 0.023426 | $2.98\times10^{-9}$ |
| Perturbed, continuous refinement | 0.070401 | 0.021637 | $1.33\times10^{-9}$ |

The grid search chose the insulin history with a tissue glucose multiplier, and it beat both alternatives in **16 of 16** omitted events in each setting. Renaming signals gave identical scores and provides no independent repeats. On canonical data the current-only law chose the current production rate with an insulin multiplier. The other-history law chose the plasma glucose history with a plasma glucose multiplier.

For a descriptive equation, refitting on all 16 canonical events gave

$$
30.20916\,\dot Z=I-Z,\quad Z(0)=25.58781,\qquad
U=U_{ii}+\frac{G_t}{225.5333+G_t}(1.29708+0.0469937 Z).
$$

$Z$ is an exponentially weighted insulin signal. Its time constant of **30.21 min** specifies gradual adjustment, with immediate response to a change, rather than a waiting period. The range 30.20893–30.20921 min across 16 overlapping fitting sets is a stability diagnostic. It carries no sampling confidence level. The initial condition is the median observed starting insulin of the fitting events.

**An example.** On train_004 at 22 min, insulin was rising. On train_010 at 238 min it was falling. The respective plasma insulin values were 184.08 and 182.14 pmol/L, with tissue glucose at 145.51 and 146.69 mg/kg. Disposal was 2.378 and 5.287 mg/kg/min. The fitted $Z$ values were 47.22 and 203.89. This near match illustrates why history helps. The current arguments are not identical.

**Could a more flexible instantaneous function still explain the data?** Yes. There were 4,291 distinct current argument vectors in 4,800 canonical post-start measurements. Identical arguments never required different responses. The sharp [sensitivity calculation](PHASE_C_PATHWAY_EVIDENCE.md) quantifies what is needed to fit all samples. We standardized each varying channel and $D$ over the post-start panel and used maximum absolute coordinate distance. Smaller numbers permit smoother explanations.

| Largest allowed error in SDs of $D$ | All current variables | Also filtered plasma glucose | Also filtered insulin |
|---|---:|---:|---:|
| 0 | 27.65 | 4.97 | 2.35 |
| 0.01 | 27.28 | 3.02 | 1.27 |
| 0.10 | 23.96 | 1.34 | 1.14 |

Here each additional variable uses the full-data grid fit. This descriptive comparison depends on the metric, the tolerance and the interventions. With zero error on the **perturbed** panel, filtered glucose actually has a slightly smaller required sensitivity than filtered insulin (3.31 versus 3.40). A bound on smoothness alone cannot select a unique pathway.

The frozen easy model has a different, approximately 11-minute filter. Its previously reported forecasts are unchanged. The 30.21-minute law above is a new diagnostic, with no access to validation or test measurements.

## 2. T2-hard exposes a change in order

Plasma glucose and insulin remain measured, while $U$ is hidden. Compare train_015 minus train_003. Both have the same 90 g meal and the same measured starts. Only administered insulin differs before minute 45. From 45 min onward every supplied forcing agrees. Both plasma insulin and plasma glucose change order.

| Difference | First extremum after the rates agree | Opposite extremum | Minimum worst error without an intermediate dynamic state |
|---|---:|---:|---:|
| Plasma insulin, pmol/L | +13.221 at 45 min | −3.796 at 112 min | 1.898 |
| Plasma glucose, mg/kg | −1.347 at 85 min | +0.575 at 198 min | 0.288 |

Under shared dynamics, equal effective preparation, fully represented history and forward uniqueness, a scalar state with common forcing cannot cross another solution and then separate. For each target, another dynamic state on a directed walk from the administered rate is required. **Another measured target can serve that role.** Feedback can also produce the reversal. This conclusion supplies no unique direction between plasma insulin and glucose. For a separate meal contrast (train_007 minus train_009) the analogous glucose bound is 56.84 mg/kg.

Further, $\dot G_p=S-D$ is unchanged by $(S,D)\mapsto(S+h,D+h)$ for any shared increment allowed in both terms. With only net balance observed, assigning an effect to disposal needs extra restrictions or a separate measurement. The frozen hard model does contain a filtered insulin contribution to the glucose derivative, with time constant about 30.37 min. This agreement is encouraging but the easy and hard views share underlying events.

| Named T2 requirement | Easy | Hard |
|---|---|---|
| Meal reaches plasma glucose | Path present. Supplied auxiliaries also change. | Matched meals support influence and intermediate dynamics. |
| Administration enters the model | Path present. Other supplied histories change too. | The isolated administration contrast supports influence. |
| Delayed plasma insulin regulates disposal | Strongest conditional model across the measured rivals. | The physical loss is hidden. The route is unresolved. |
| All requirements together | Graph requirements represented. Scientific conjunction open. | Graph requirements represented. Scientific conjunction open. |

In each case **open** means the observations do not settle every clause against suitable alternatives. It is compatible with retaining and forecasting a model.

## 3. Why the set of rivals matters for the whole specification

We ran the [planned synthetic control](PHASE_C_PATHWAY_PLAN.md) using four schedules, 24 post-start values per observed variable and schedule, and independent Gaussian errors with SD 0.15. Test the conjunction of input $w$ affecting stock $G$ and regulator $R$ affecting loss $D$ through a distinct dynamic intermediary. The extra mathematical signal $h$ can vary $R$ separately from its ordinary driver $u$.

Without $h$ the equations $\dot R=u-R$, $\dot Z=R-2Z$ and $\dot V=u-2V$ with zero starts imply $Z=R-V$. Thus a current response to $R$ and a separate filter of $u$ can exactly mimic the delayed regulator model. Hiding $D$ also permits a change in supply to mimic a loss.

**A flaw in our first comparison mattered more than measurement precision.** We allowed delayed and current effects together on the proposed route, but omitted the same combinations on its rivals. We added these missing alternatives retrospectively, crossing four slow routes with presence or absence of the current term and the stock input. This took 12 graphs to 16. We kept the original graphs and the noise draws for their fixed-coefficient controls.

The true mixed graph has both delayed and current action and the stock input, with unit coefficients. Each row uses 1,024 independent noise draws. Support means all surviving alternatives meet both clauses.

| Experimental design | Supported, first 12 | Supported, all 16 | Open, all 16 | No survivor, all 16 | Mean joint posterior, all 16 |
|---|---:|---:|---:|---:|---:|
| Ordinary schedules, loss hidden | 999 | 0 | 1,009 | 15 | 0.333 |
| Ordinary schedules, loss observed | 992 | 0 | 992 | 32 | 0.500 |
| Regulator varied separately, loss hidden | 1,006 | 0 | 1,006 | 18 | 0.500 |
| Regulator varied separately, loss observed | 996 | 996 | 0 | 28 | 1.000 |

In the second row the mean posterior had been 0.99999998. After including the missing rival the 0.500 reflects an equal division of prior weight between indistinguishable explanations. Allowing an arbitrary division within equivalent groups gives mean endpoints effectively 0 and 1. These are synthetic results. They assign no odds to T2.

For the last design the complete comparison also supported the pure serial truth in 1,005/1,024 and challenged the false requirement under the parallel truth in 1,002/1,024. The remaining draws had no surviving alternative. In the mixed case, a check using just the matched return to a common input, without the complete equation comparison, supported the conjunction only 59/1,024 times. Extra power came from stronger modeling assumptions.

### Accuracy and weak signals

In a separate experiment, draw the true graph uniformly from all 16 and active coefficients independently from standard normals, matching the declared prior. Each row below uses 8,192 draws. A wrong decisive answer means at least one false support or challenge among the joint assertion and the tested component and weaker assertions. The Brier score is the average squared difference between the raw joint posterior and the truth indicator, where smaller is better. The probability summaries include all replicates for evaluation. The user-facing rule withholds an assessment when no family survives.

| Experimental design | Any wrong decisive answer | Joint Brier score | Largest error from multiplying marginal probabilities |
|---|---:|---:|---:|
| Ordinary, loss hidden | 17/8,192 | 0.09168 | 0.056 |
| Ordinary, loss observed | 24/8,192 | 0.07565 | 0.084 |
| Regulator varied separately, loss hidden | 43/8,192 | 0.07920 | 0.080 |
| Regulator varied separately, loss observed | 19/8,192 | 0.02541 | 0.119 |

The [2.5% bound](PHASE_C_PATHWAY_EVIDENCE.md) on any false decisive conclusion applies per assessment given coverage, valid labels and correctly whitened Gaussian errors. It is a design choice. The observed rates do not guarantee performance outside those assumptions. A correct graph can be excluded while the method still avoids a wrong decisive claim.

In the original 12-graph comparison, setting both active coefficients of the serial truth to 0.03 gave a mean joint posterior of 0.00874 even with both design improvements. The confidence rule returned 1,003 unresolved, 15 empty and six wrong challenges. A prior that expects appreciable effects can penalize small real effects. An added common two-SD bias in every regulator measurement left no survivor in all 1,024 draws. Other kinds of missing rivals, such as those in the first table, can fit perfectly and evade this check.

## 4. Coverage of the current suite

We compiled 90 obligations in 28 training packets. They include 46 input-use requirements, eight exclusions and 36 mechanism requirements. Some imply others. All 28 primary selections represented the required graph implications, using 26 conservative dependency lists and two structural descriptions. Nine frozen receipts also flagged exact interpolation conflicts. Their worst necessary deviations were at most $1.59\times10^{-8}$ in the respective units. Such small differences can arise from numerical integration and they have no registered uncertainty scale.

A separate check retained the strongest reversal per isolated source and target. We found 24 across eight variants. A suitable route was present in 23, and the frozen predictions reversed sign somewhere in the common interval in 21. Renamed versions and repeated targets are dependent. A sign change can occur at the wrong time. The three misses were on named CSTR-hard. For one feed-temperature contrast the observed temperature gap changed from +8.847 to −0.158 K. The fitted gap stayed positive. The other two misses had possible routes, showing that graph compliance alone can be insufficient.

No calibrated joint probability was issued on the public suite. The assessment would need a justified observation model, credible alternatives including violations, and data independent of family selection or a likelihood accounting for that selection. We used the formal interpretation supplied by the project. All diagnostics were restricted to training data or simulation.

## 5. Reproduction

Use the project environment at commit `1a0ab073` or the accompanying documentation commit. Run from the project root. The first two jobs are self-contained. The other four require the existing local compiled training packets and frozen method archive. Use a fresh destination for a new study. Repeating commands against the same destination reuses sealed stages. Add `--smoke` to either simulation with a different output directory for a quick check.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=output/pathway-reproduction
comp=output/formal-rehearsal-20261222/compiled
frozen=output/formal-freeze-20261223/main/method
pin=0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1

python -m scripts.pathway_assessment.study "$out/registered"
python -m scripts.pathway_assessment.sensitivity "$out/extended"
python -m scripts.pathway_assessment.audit "$comp" "$frozen" "$pin" "$out/audit"
python -m scripts.pathway_assessment.replay "$comp" "$frozen" "$pin" "$out/replay"
python -m scripts.pathway_assessment.reconstruction "$comp" "$frozen" "$pin" "$out/reconstruction"
digest=$(shasum -a 256 "$out/reconstruction/results.json" | cut -d ' ' -f1)
python -m scripts.pathway_assessment.checks "$comp" "$frozen" "$pin" "$out/reconstruction" "$digest" "$out/verification"
```

We used 33 log grid points from one quarter of the shortest sample interval to two event durations for $\tau$, and 0.01 to 100 times the median positive post-start argument for $K$. Two local 17-point grids refined the winning argument pair in each family. Signed linear coefficients were estimated by least squares. The continuous follow-up refit the same argument pair within the original bounds on the same 15 events. It did not optimize on the omitted response. As a numerical check, independent matrix exponential propagation reproduced all 192 stored grid reconstructions to a maximum absolute difference below $2.05\times10^{-14}$. These comparisons do not certify global optimality.
