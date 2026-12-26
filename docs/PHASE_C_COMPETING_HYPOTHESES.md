# Assessing a specification against automatically generated alternatives

Development study, 26 December 2026 UTC. The [design](PHASE_C_RIVAL_PLAN.md), [equation choices](PHASE_C_RIVAL_PUBLIC.md), [noise experiment](PHASE_C_RIVAL_STRESS_PLAN.md) and [transfer test](PHASE_C_RIVAL_TRANSFER_PLAN.md) were recorded before their respective comparisons. The [shared history](PHASE_C_RIVAL_SHARED_EDIT.md) and [sign protection](PHASE_C_RIVAL_SIGN_CONTROL.md) studies are follow-ups. This work leaves the frozen discovery pipeline, published inputs and official scores unchanged.

**Finding.** Deleting a required term can greatly overstate the evidence for a mechanism. The useful comparison lets another cause explain the same effect. In an experiment with a known answer, 1,000 out of 1,024 apparent confirmations of the wrong mechanism became unresolved once the generator included the competing explanation. An independent intervention then made the two mechanisms distinguishable.

## What the algorithm sees

A formal task supplies the observed targets, driver and auxiliary roles, exclusions, mechanism requirements, permitted initialization and access rules. The meaning of these roles comes from the reviewed specification. We supply general mathematical operators for current and delayed responses, regulated removal, transport and exchange, nonlinear feedback and thresholded stores. The [compiler](../scripts/competing_hypotheses/grammar.py) branches on those types. Benchmark IDs, channel spellings, intervention indices and simulator equations do not choose operators. The [public reader](../scripts/competing_hypotheses/public.py) uses the prior release to verify input identity. No previously selected equation is supplied to the constructor.

The scope is a directed acyclic set of response equations or one supported physical process subject to its role restrictions. The procedure does not infer new kinds of physical law. Unsupported compositions, cyclic response dependencies or oversized products require a different search. The unit tests include renamed symbols, unrelated roles and failures. All real observations used below are from training.

### Search once, ask many questions

Let $R_j(h)$ be the answer to requirement $j$ on a complete hypothesis $h$, including its graph and any required mathematical meaning. Let $F(h)=\{j:R_j(h)=0\}$. The compliant class has $F(h)=\varnothing$. A competitor for $i$ must have $i\in F(h)$. Prefer those minimizing $|F(h)\setminus\{i\}|$. This isolates the question when possible. For the whole specification the competitor set is **every** $h$ with $F(h)\ne\varnothing$. A separate question about a single requirement may need to change other clauses with it.

~~~text
Compile the obligations and bounded choices for each mathematical role.
For each joint choice, including combinations of edits
    Build its graph and realize the physical predicates.
    Recompute all paths, memory, initialization and clause answers.
    Record the set of failed clauses.
For each clause
    Find every smallest set of other clauses that must change with it.
    When isolation fails, seek a proof using the other requirements alone.
For each fitting split
    Fit each graph and rate setting once, allowing its own coefficients.
    Select by fitting error, using simpler candidates for numerical ties.
    Save predictions of all selected representatives before scoring.
Report the opposing explanations, independent comparisons, ties and warnings.
For calibrated controls, evaluate all graph answers jointly on the same draws.
~~~

The [generator](../scripts/competing_hypotheses/generation.py) checks the whole product before starting. With $K=\prod_j k_j$ settings, $m$ requirements and $L$ numerical choices per graph, the structural stage visits $K$ graphs and the numerical stage costs at most $KL$ candidate fits per split for a common bound $L$. A numerical fit may use several linear solves or integrator calls. Answers are reused across all $m+1$ questions. The default limit is 4,096 structures per task. This is exponential in the number of independent choices. A truncated search cannot prove a mechanism necessary.

[Implication checks](../scripts/competing_hypotheses/logic.py) weaken a dynamic pathway to necessary reachability and try every allowed witness for disjunctions within a separate budget. If every permissible choice implies the requested path, the other clauses already require it. A graph satisfying only the weaker conditions need not be a viable physical model. The distinction matters for claims about failed isolation.

## Probabilities and decisive answers

For the calibrated controls, conditional on a fixed observation design, write the whitened response as $Y=\mu_h+B_h\theta+\epsilon$ with independent standard Gaussian error. For an independent standard Gaussian prior on $\theta$, the integrated likelihood is a Gaussian density with mean $\mu_h$ and covariance $I+B_hB_h^\top$. Give each attainable pattern of clause answers equal prior mass and divide its mass equally among its graphs in the main control. This is a modeling choice. With graph weights $w_h$ proportional to prior mass times integrated likelihood,

$$
P(R_i\mid Y)=\sum_h w_h R_i(h),\qquad
P(\text{all}\mid Y)=\sum_{h:F(h)=\varnothing}w_h.
$$

Multiplying marginal probabilities would ignore dependence. If two graphs have the same predictive law, their relative odds stay at their prior odds. The [assessment](../scripts/pathway_assessment/questions.py) can also report a range by allowing the mass within each identical-law group to move freely between its labels. A requirement with no opposing label is an assumption of the search.

A **separate** confidence rule makes decisive statements. In the whitened space, form the affine span of all tested mean families. Test the residual perpendicular to that span. Also test, inside the span, the residual perpendicular to each graph's own affine family. Under a true graph with arbitrary fixed coefficients, both squared residuals have central chi-squared distributions, with degrees of freedom given by the corresponding codimensions. Each test spends $\alpha/2$ with $\alpha=0.025$ here. Keep a graph if both tests pass. A zero-dimensional residual always passes.

- **Support** or **challenge** requires all survivors to agree, with both answers represented before testing.
- **Unresolved** preserves competing survivors with different answers.
- **No survivor** flags a problem with the family, fit or assumptions and suppresses probability readout. It does not diagnose the specification as wrong.

If the true labeled graph is present, the whitened Gaussian law is correct and the tested spaces were fixed independently of the assessment measurements, any wrong decisive answer requires discarding that graph. The union bound gives probability at most $\alpha$ for **any** wrong decisive answer in that assessment, including the conjunction. This is neither a guarantee for posterior probabilities nor a simultaneous guarantee over repeated studies. A missing true mechanism invalidates this argument. Holding the common span and each old graph test fixed ensures that adding graphs cannot reverse a nonempty unanimous verdict directly. It can make that verdict unresolved, or change an empty assessment.

## What changed with known truth

The first comparison has a free current response and a slow one, crossed with a separate stock input. The partial search permits the slow rival only when the extra current response is absent. The full search crosses all choices. Four measurement and intervention designs provide 8,192 draws each. All searches see the same noisy data. These are synthetic test cases with known graph labels. A false label may be observationally indistinguishable from a true one.

| Whole specification, unless stated | Delete terms | Partial replacement | All combinations |
|---|---:|---:|---:|
| Any wrong decisive answer, including components, of 32,768 | 3,908 | 1,707 | 110 |
| False support of 24,634 false specifications | 1,823 | 810 | 14 |
| False challenge of 8,134 true specifications | 6 | 11 | 19 |
| Correct support | 5,256 | 3,047 | 1,345 |
| Correct challenge | 132 | 2,403 | 4,404 |
| Unresolved | 20,790 | 24,012 | 26,510 |
| No survivor | 4,761 | 2,485 | 476 |
| Brier score on the same 28,007 nonempty assessments | 0.12610 | 0.11052 | 0.10080 |

The Brier score is mean squared error against the Boolean truth. The generating prior favors the larger search. On separate fixed-coefficient controls, the raw score **worsened** from 0.01127 to 0.03696 when the smaller set already contained the truth. It improved from 0.62585 to 0.11666 where the truth was absent from that set. Raw scores include probabilities withheld on empty assessments. These results measure the effect of coverage with unequal search sizes. They do not establish greater efficiency at equal computing cost.

### An exact obstruction and a way to test it

Take zero initial deviations and distinct positive rates.

$$
\dot r=f-ar+h,\qquad \dot z=r-bz,\qquad
\dot v=f-bv,\qquad q=(r-v)/(b-a).
$$

The required serial route feeds $z$ to the loss. A parallel rival uses current $r$ and $v$ instead. Subtraction gives $\frac{d}{dt}(q-z)=-b(q-z)+h/(b-a)$. Thus $q=z$ for **every** shared drive $f$ when $h=0$. The competing graph is a change of coordinates then. With loss observed, a synthetic truth using the parallel route and an additional current effect produced 1,000 false supports and 24 empty sets under deletion. The partial search missed the necessary combination too. The complete set gave 1,000 unresolved and 24 empty. With a drive $h$ known to affect only the regulator, the complete comparison correctly challenged the false path in 1,005 of 1,024 trials and supported a real serial path in 1,006 of 1,024. This is a controlled contrast, not an assumption that such an intervention exists in the public tasks.

### When even the larger comparison is wrong

A [fresh task](../scripts/competing_hypotheses/transfer.py) requires both drivers and memory of $x$. Let $y=w+u+cu^2$ where $w=x$ or $\dot w=32(x-w)$. All candidate laws omit the quadratic term. The 16-graph search allows immediate, filtered, mixed or absent effects independently. The four-graph search only retains or deletes the two nominated effects. Each row covers 16 designs times 512 errors. The same noise is reused across all six truths. Both choices of $w$ have the same residual outside the larger search.

| $c$ | Empty in expanded search, either $w$ | Predicted empty rate | Correct supports if delayed | False supports if immediate |
|---:|---:|---:|---:|---:|
| 0 | 83 / 8,192 | 1.25% | 8,105 | 41 |
| 0.025 | 104 / 8,192 | 1.45% | 8,084 | 42 |
| 0.25 | 6,354 / 8,192 | 77.01% | 1,827 | 111 |

One candidate spans all five columns. With 160 observations, no expanded model survives precisely when the common residual exceeds the central 98.75% chi-squared quantile with 155 degrees of freedom. Under misspecification its noncentrality is the squared whitened distance of the true mean from that span. The last prediction averages the resulting tail probabilities over designs. This uses the known synthetic mean only for auditing. A weak missing term can easily survive.

The instantaneous linear case illustrates another limit. Deletion gave 8,191 empty sets. Expansion gave 8,068 unresolved, 83 empty and 41 mistaken supports. There were no decisive challenges. A mixed model can approximate a purely instantaneous one with an arbitrarily small memory coefficient. A claim about a *minimum effect size* would be a stronger, different scientific requirement.

## Public training evidence

We evaluated 28 variants, including different presentations of the same experiments. These are 90 scientific requirements and 28 conjunctions. The generator covered all 90 with at least one opposing graph. The two paired searches contained 860 and 8,852 structural choices summed over tasks. The expanded set included the smaller one. Both used the same mathematical solvers and rate grids. The larger search evaluated 125,400 graph and rate settings across 56 complementary training splits.

| Can we violate just this clause? | Requirements |
|---|---:|
| Yes, already by deletion | 34 |
| Yes, with new alternatives | 15 |
| No, remaining clauses imply it | 32 |
| No isolated alternative within the grammar, no implication proved | 9 |

Of the 32 implications, two require transitivity. In two variants a meal must affect glucose or insulin and a delayed route must go from insulin to glucose. Either choice implies a path from the meal to glucose. A direct link is not required. The other nine linked comparisons need a richer construction before claiming independence or necessity. A declared path can be inactive after fitting. Eight of 92 fitted input checks showed no appreciable response, all in splits where the sole infusion was left out of fitting.

The public experiment holds the original compliant reference fixed. Both sides fit one half of alternating whole training events, predict the other half from supplied inputs and permitted initial values, then swap. Loss is equally averaged over targets and splits, normalizing squared post-start errors by fitting variance. A constant signal uses the larger of one and the absolute level as its scale. The smaller comparison's fitted reference is verified across experiments. The release includes other analyses with a separately selected compliant representative, labeled by search.

- On the 34 individually comparable requirements, the new opponent's error fell in 17 comparisons, tied in 12 and rose in five. Only fitting loss was optimized. Ten numerical preferences flipped toward the opponent and three toward the reference. Four comparisons had domain warnings and 16 had linearly dependent columns. With a tolerance of 5% of reference error, only the two versions of the coupled basin switched sides. This tolerance is a sensitivity analysis.
- For the 28 complete specifications, nine numerical preferences flipped toward the opponent and three toward the reference. On 20 of 56 splits there was at least one opponent making the same predictions as the reference at every supplied output and time. Deletion alone gave four such matches. With a distance threshold of $10^{-10}$ the counts were 20 and 12. A numerical tie alone is weaker than an equation identity.
- In the clean coupled-store example, blocking the outlet scored 30.82 against the reference's 0.1453. Halving the transferred flow scored 0.1479. Combining that change with an unthresholded upper outlet scored 0.1312. Each side won one split. The observed curves do not identify the physical transfer fraction.

### Delayed insulin action

Orion independently reconstructed the measured disposal component $D=U-U_{ii}$ in the four relevant presentations. They represent two numerical designs. Using the other measured signals throughout each omitted event, the best two-history model with insulin history beat the strongest matched alternative without insulin history on all 16 omitted events in each design. Canonical NMSE was $9.17\times10^{-10}$ versus $2.41\times10^{-6}$. The latter improved roughly 9,700-fold over a one-history rival. In the perturbed design the scores were $6.33\times10^{-10}$ and 0.00461. This is conditional reconstruction with observed predictors, distinct from forecasting every output.

In the independent full-response comparison, all 728 compliant structural settings in the expanded linear-regulator family admitted the parallel realization. For the 364 with unmeasured disposal, moving the delayed contribution to the opposite side of the net balance is also indistinguishable when signed terms are allowed. The evidence favors a useful predictor. It cannot uniquely locate the physical delay.

The coefficient-free checks supplied conditional error thresholds for 22 requirements, including two necessary conditions for stronger claims. In one training pair a reversal in insulin ordering implies a maximum error of at least 138.45 pmol/L for scalar dynamics driven by identical histories during the reversal. That error concerns both routes. A separate rule therefore permitted additional filtered forcing on both sides after a shared failure on fitting trajectories. It triggered on ten splits. Protecting sign constraints and retaining the previous fit when the new forecast violated a declared sign reduced insulin NMSE in the named canonical hard case from 0.46975 to 0.40808. The parallel identity survived this edit. Sampled sign checks cannot guarantee sign between samples.

### Additional measurements on the public designs

In a **separate simulation**, use the trained predictions as fixed possible means and scale independent noise by the fitting standard deviations. At relative noise 0.1 and 0.5 respectively, any incorrect decisive answer fell from 1,342 to 69 and from 1,341 to 82 out of 57,344 synthetic draws per level. The gain came entirely from newly represented opponents. On common nonempty trials the Brier scores changed only from 0.04296 to 0.04231 and from 0.08342 to 0.08253. These hypothetical measurements do not calibrate the actual public records.

The [base assessment](PHASE_C_PATHWAY_RESULTS.md) and this study retain a distinction between forecast comparisons, conditional mathematical implications, and statistically calibrated evidence. No official training packet supplied the observation law and independent assessment observations needed for the probabilistic result. The pipeline therefore withholds a posterior for these records. Violating opponents remain diagnostic tools only.

### Independence from signal names

In a separate invariance check we replaced every channel label and training event identifier using a random bijection per packet, preserving the order, numeric inputs and formal roles. All 8,852 graph settings and their violation sets matched after undoing the renaming. Repeating the 125,400 numerical trials across all 56 splits produced identical selected settings, fitting errors and forecasts in all 2,832 comparison slots, including repeated references. This checks independence from the 160 channel spellings and 408 event identifiers. Transfer to a new type of task would require additional evidence.

## Reproduce the comparison

Use the repository root with project dependencies installed. The two generic controls require no project data. Each output root pins its settings, code, environment and stages. Repeating the command verifies and reuses completed stages. Use a new directory for a different protocol or a smoke run.

~~~bash
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=output/rival-reproduction
python -m scripts.competing_hypotheses.simulation "$out/controls"
python -m scripts.competing_hypotheses.transfer "$out/transfer"
pytest -q tests/test_rivals_*.py
~~~

For the public comparisons, set `comp` to the verified formal training packets and `method` to the corresponding method release. The following paths are local project artifacts. A source checkout alone does not contain the frozen packets.

~~~bash
comp=output/formal-rehearsal-20261222/compiled
method=output/formal-freeze-20261223/main/method
pin=0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1
python -m scripts.competing_hypotheses.public "$comp" "$method" "$pin" "$out/release_public"
python -m scripts.competing_hypotheses.stress "$comp" "$method" "$pin" "$out/release_stress"
python -m scripts.competing_hypotheses.bounds "$comp" "$method" "$pin" "$out/bounds"
python -m scripts.competing_hypotheses.recheck "$comp" "$method" "$pin" "$out/release_edit"
python -m scripts.competing_hypotheses.protection "$comp" "$method" "$pin" "$out/protected"
~~~

Use the printed raw public and stress result digests as `pub_sha` and `stress_sha` after verifying the plans. For this release the values were as follows.

~~~bash
pub_sha=dbcb53b9d2c46212f7fdff5419b86e2437bef79560e9b8539e730c8feb1aab78
stress_sha=9801bde51bb12682e3a886e810798767441ac6ac3a1a276498d4b8408445ab72
python -m scripts.competing_hypotheses.paired "$out/release_public/results.json" "$pub_sha" \
  "$out/release_stress/results.json" "$stress_sha" "$out/release_paired.json"
python -m scripts.competing_hypotheses.logic "$out/release_public/results.json" "$pub_sha" "$out/logic.json"
~~~

Use `logic.json` for the final direct and transitive implications. The simpler implication check in `release_paired.json` stops at 30. A different runtime or source digest can change result hashes.
