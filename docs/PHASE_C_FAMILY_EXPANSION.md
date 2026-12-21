# Which equation families help?

[Full training rehearsal](PHASE_C_FULL_TRAINING_REHEARSAL.md) · [Search](../scripts/curve_families/search.py) · [Fitting](../scripts/curve_families/fit.py) · [Measurement error](PHASE_C_UNCERTAIN_STARTS.md)

A family specifies a mathematical dependence without naming its arguments.
For example, \(H(X,Y)=X/(1+Y^2)\) describes an effect that weakens as the
second argument moves away from its center. The proposal leaves open what
quantities play these roles, the scale, the sign of the effect and whether
the term survives a complete fit.

This is an isolated revision experiment on the retained training models.
It leaves the previous decisions and benchmark data intact. The
[17-request experiment](PHASE_C_FAMILY_PROPOSAL_TRIAL.md) and
[new input schedules](PHASE_C_FAMILY_REPLICATION.md) now compare actual
GPT-OSS-20B suggestions with these controls. The previous
[20B study](PHASE_C_PUBLIC_INTERPRETATION.md) asked for a named source and
one of three predetermined shapes. Its replies cannot answer the new question.

## What is fixed?

Every policy starts with the same equation graph, parameters, declared
input roles, initializers and training trajectories for that task.
[Eligibility](../scripts/curve_families/parents.py) depends on those objects.
There is no branch on a benchmark identifier or the size of its error.

The first implementation changes one measured differential output \(y\)
in a fully differential system. It allows upstream latent dynamics and
self-dependence of \(y\). It requires an observed start for \(y\) and no
outgoing edge from \(y\) to another state. It also checks for compatible
domains, adjustable gains and varying sources. Existing balance and fixed
context constraints require separate support. The algorithm preserves
the inherited contract and checks, which include domain assumptions
encoded by the earlier reader. This does not establish that the earlier
reader would interpret arbitrary prose correctly.

Of 28 variants, 11 qualified. Eight multi-output models, four with a
different equation representation, four with fixed context and one
without the required terminal structure were outside this experiment.
A skipped model retains its original recommendation. This experiment
says nothing about the value of these edits on the other 17 models.

## Expansion and selection

1. **Summarize the training fit.** Simulate the parent. For each active
   source \(s\) of \(\dot y\), fix \(m_s\) at its median starting level
   and \(d_s\) at its largest absolute departure from that center. Use
   simulated state levels and supplied forcings. Keep varying sources.
   Summarize counts and mean standardized observation minus prediction
   in five bins per source and five bins of progress through an event.
   These are residual associations. They do not identify a causal effect.
2. **Offer families.** The language model sees the public request, equations,
   output, sources and these summaries. Its three output slots accept
   symbolic shapes with placeholders. The [grammar](../scripts/curve_families/grammar.py)
   restricts powers to 2 and 3, permits small integer constants, arithmetic,
   sine, tanh, sigmoid and exponential, and limits each shape to eight
   operations. The runtime checks the syntax, interval bounds on denominators
   and exponentials, expression size and duplicates. The screening is
   conservative and can reject safe expressions. It removes some obvious
   duplicates but does not decide general mathematical equivalence.
3. **Bind arguments.** For each legal shape enumerate source assignments,
   including repeated sources, and a shared \(b\in\{1,3\}\), skipping the
   redundant second scale for the built-in homogeneous monomials. Bind
   \(X=b\tanh((s-m_s)/d_s)\), and likewise for \(Y\). Add the centered rate
   \(a[H(X,Y)-H(0,0)]\) with \(a=0\) initially. The old model is nested.
   This preserves the field at the centered arguments before refitting.
   It does not fix every event's initial derivative. No observation after
   time zero is used as a state input.
4. **Rank locally.** Recompute the response to each untried addition at the
   current fitted model. Project out the changes already possible by
   refitting the adjustable gains. Select the highest predicted improvement
   above numerical tolerance with a valid complete formula. Break ties
   by expression length then canonical text.
5. **Fit and check.** Run at most two constrained fits per round with
   at most 100 objective evaluations per start. Only adjustable gains
   entering the output field linearly, independent of other parameters
   and unused elsewhere, are eligible. Keep the upstream model fixed.
   The [same optimizer](../scripts/recovery_feedback.py) uses event losses,
   event caps, regularization and analytic sensitivities. Both starts must
   converge to adequate agreement. Recheck the actual equations by
   numerical rollout at successively finer resolutions. Require improvement
   over the current score and [protect](../src/autoformalism/research/fit_protection.py)
   both the original and current responses, effective sources, domain,
   event errors, intervention contrasts and features. The per-event
   allowance is 10% except for the worst event, which cannot regress,
   subject to numerical tolerance. An unchanged parent can retain warnings.
6. **Repeat** for at most three rounds. Preserve all failures. An unusable
   LLM reply keeps the parent in that arm. The proposals are generated
   once per case and reused across rounds. All choices precede scoring
   on any new simulated schedules.

### Which shapes are searched?

Use \(S=\{X,XY\}\) and \(G=\{\sin X,\tanh X,\exp(-X^2)\}\).
One deterministic expansion rule adds the following set at depth \(d\).

\[
 B_d=\{X^2Y^d\}\ \cup\ \{Y^{d-1}g(X):g\in G\},\qquad d=1,2 .
\]

| Policy | Shapes at rounds 1, 2 and 3 |
|---|---|
| Refit only | None. Refit the existing gains each round. |
| Small fixed | \(S\) throughout |
| Three extra shapes | \(S\cup G\) throughout |
| Wide immediately | \(S\cup B_1\cup B_2\) throughout |
| Progressive | \(S\), then \(S\cup B_1\), then the full wide set |
| LLM plus small | \(S\) plus up to three valid proposals throughout |
| LLM plus wide | The wide set plus the same proposals throughout |

The progressive rule gives 2, 6 and 10 templates before binding arguments.
The rule, depth and numerical budgets are choices made in advance.
The size can follow from a grammar and a stopping rule. There is no need
to list every expanded equation. A larger vocabulary changes which fits
receive the limited budget. An extra family can displace a successful
candidate. A new composition outside the fixed menu is possible in the
LLM arms, while a new primitive operator would need its own implementation
and safety checks.

### What does the ranking guarantee?

Let \(r\) be the stacked observed minus predicted post-start errors,
weighted so that \(\|r\|^2\) is training NMSE. Each event gets equal weight
and uses the common training output standard deviation. Let \(J\) be the
weighted rollout Jacobian for the existing adjustable gains. For one new
gain let \(z\) be its weighted rollout derivative at zero. Define
\(z_\perp=(I-JJ^+)z\). The exact **additional** reduction in the local,
unconstrained linear least-squares loss is

\[
 \min_v\|r-Jv\|^2-\min_{v,a}\|r-Jv-az\|^2
 =\frac{(r^\top z_\perp)^2}{\|z_\perp\|^2}.
\]

For a zero projected direction the reduction is zero. This follows by
first minimizing over \(v\), then projecting the remaining residual onto
the one new direction. The [implementation](../scripts/curve_families/tangent.py)
uses numerical rank tolerances. Ranking is optimal for this one-step
linearized criterion over the screened pool. It has no such guarantee
for the nonlinear fit, constrained objective or future interventions.

The graph condition is useful computationally. The new gain cannot affect
an upstream state. For each Runge–Kutta step the scalar sensitivity obeys

\[
 w_{i+1}=A_i w_i+\sum_{j=1}^4 B_{ij}\phi(s_{ij}),\qquad w_0=0.
\]

Here \(\phi\) is the centered new term and \(s_{ij}\) are the original
stage levels. The multiplier \(A_i\) is the derivative of the step with
respect to its incoming output. \(B_{ij}\) is the derivative with respect
to an additive rate at stage \(j\). The derivative of \(\phi\) with respect
to state is multiplied by the zero initial gain. That is why the same
multipliers serve every candidate. This differentiates the discrete
integrator at smooth points. Finite differences of full nonlinear rollouts
are a test of the implementation. With \(N\) substeps, \(K\) bounded-size
terms, \(m\) scored samples and \(p\le m\) adjustable gains, the shared
screen after generating the existing Jacobian costs
\(O(NK+mp^2+mpK)\) arithmetic plus evaluation of the parent. The code
evaluates 32 candidate columns at a time.

## Training results on saved parents

All 11 variants used all 16 training trajectories. Five comparison arms
each used 66 optimizer starts. The objective call counts and number of
screened bindings differ. The six datasets column gives each distinct
set of training arrays one vote, averaging over its variants first.
Grouping ignores names, preserves roles, and compares entire aligned
arrays. The six datasets can still share outcomes and are not independent
replications.

| Search | Improved vs parent | Mean NMSE, 11 variants | Mean NMSE, 6 datasets | Bindings screened | Objective calls |
|---|---:|---:|---:|---:|---:|
| Parent | — | 0.01638226 | 0.01509299 | — | — |
| Refit only | 1 | 0.01637352 | 0.01507696 | 0 | 652 |
| Small fixed | 8 | 0.01591021 | 0.01464023 | 783 | 1,040 |
| Three extra shapes | 8 | 0.01572642 | 0.01446867 | 1,899 | 1,052 |
| Wide immediately | 4 | 0.01572713 | 0.01447213 | 10,491 | 1,039 |
| Progressive | 8 | 0.01589142 | 0.01462409 | 4,749 | 1,050 |

The three extra shapes beat the small menu on five variants and tied on
six. Wide and progressive each had four wins and three ties head to head
(tolerance \(10^{-10}\)). The nearly identical overall means of the wide
and three-shape extensions conceal different individual choices.
For example, on the named hard reactor the three-shape search retained
a squared transformed input and a Gaussian of a simulated latent state.
Its NMSE fell from 0.00091102 to 0.00063344. An easy device variant kept
the parent under wide search and improved from 0.072034 to 0.069909 with
the three extra shapes.

After selection, a separate check spent two more starts on the equation
immediately before each last accepted addition. Across 28 such comparisons,
the shorter refit improved its own score in nine, kept the earlier score in
17 and failed independent checks in two. The longer equation always had a
lower retained training score. Those 56 extra starts never influenced the
choices above. These are conditional comparisons selected for successful
expansion. They do not estimate the probability of success or generalization.

All 1,056 event replays matched the saved predictions after masking
post-start targets. Doubling numerical resolution from eight to sixteen
substeps changed any output by at most \(1.76\times10^{-7}\) training
standard deviations. This checks the numerical replay. The parents and
edits were fitted on these same observations. No official validation or
test data enter the comparison.

### Follow-up on the individual fixed shapes

All five gains over the small menu included a centered Gaussian of a
transformed source. Appearance in the selected equation alone cannot
establish that adding the Gaussian to the menu caused those improvements.
For example, an alternative shape may direct the algorithm to try a
different equation in its first round, changing the rest of the search.

A separate [factorial comparison](../scripts/curve_families/ablation.py)
holds the small menu, parents, data, starting rules, tolerances and
optimization budgets fixed. It varies the availability of the three
extra shapes in all eight combinations. It reuses the completed empty
and full combinations. The other six combinations use the same
function that binds proposed shapes, with the fixed subset supplied as
input. No language model is queried. All models undergo the same masked
replay. No result changes the original comparison or any future prompt.

For one shape, compare its presence and absence for each of the four
choices of the other two shapes and each of the 11 variants. These
44 comparisons overlap. This estimates the effect of making a shape
available within a particular search budget. It cannot establish that
the shape represents a true physical mechanism. The analysis was
initiated after inspection of the original results.

The six additional combinations used 396 optimizer starts. A repeat
from checkpoints reproduced the summary byte for byte. Counts below use
an absolute NMSE tolerance of \(10^{-10}\). Lower and higher refer to the
training error after making that shape available.

| Extra shape | Lower | Same | Higher | Mean change in NMSE |
|---|---:|---:|---:|---:|
| \(\sin X\) | 7 | 34 | 3 | −0.00000477 |
| \(\tanh X\) | 4 | 34 | 6 | +0.00001022 |
| \(\exp(-X^2)\) | 14 | 28 | 2 | −0.00018923 |

The small menu plus the Gaussian alone decreased mean training NMSE
from 0.01591021 to 0.01573641, recovering 94.6% of the decrease to
0.01572642 with all three shapes. Giving each distinct dataset one vote
gave 94.7%. The Gaussian alone helped on the easy device and
the named hard reactor. Both device variants used the same data.
All three shapes together also improved two T1 variants over the small
menu. On one of them, offering sine and tanh alone did even better
(0.00767008 versus 0.00767754). With a fixed fitting budget, the
search can miss a better equation already available in the larger menu.

## Independent synthetic controls

These controls separate two questions. Can the algorithm exploit an
appropriate suggestion? Can a proposer supply it without seeing the answer?

The [first experiment](../scripts/curve_families/positive.py) deliberately
supplied the same three shapes for every case, including the linear case.
These were \(X/(1+Y^2)\), \(\sin(X)\exp(-Y^2)\) and \(\tanh(X+Y)\).
The algorithm could also use the small menu. It received a fitted linear
parent with two input signals and the fixed decay rate. The data generator
integrated continuous linear interpolants by Gauss–Legendre quadrature.
Fitting used RK4. The generating equation was

\[
 \dot y=0.12+0.35u-0.31v-0.45y+h(u,v),\qquad y(0)=0.
\]

Ten noiseless simulated schedules informed the search. After freezing
all choices, six newly generated schedules measured forecast NMSE
using the training scale.

| True addition, \(X=3\tanh(u),Y=3\tanh(v)\) | Parent | Small | Wide | Supplied |
|---|---:|---:|---:|---:|
| None | 8.43e−22 | 8.43e−22 | 8.43e−22 | 8.43e−22 |
| \(0.9\tanh(u)\tanh(v)\) | 0.259 | 1.07e−11 | 1.58e−11 | 1.07e−11 |
| \(0.4X/(1+Y^2)\) | 0.104 | 0.100 | 4.14e−5 | 2.64e−13 |
| \(0.7\sin(X)\exp(-Y^2)\) | 0.159 | 0.159 | 0.0143 | 8.45e−13 |

With supplied shapes, the algorithm kept the linear model and recovered
the correct first addition, source assignment and scale in all three
nonlinear cases. It also admitted tiny further terms. A [separate check](../scripts/curve_families/continuation.py)
refitted the simpler equation immediately before its last accepted
addition. The simpler refits achieved NMSE below \(5\times 10^{-12}\)
on all three new-schedule panels. In two cases their errors were even
lower. This motivates a simpler-model comparison before attributing a
gain to another term. The results are positive controls with deliberately
favorable coverage, known decay, matched input transformation and no noise.

An early fixture used the old `scalar` contract, which invokes thermal
constraints. That rejected every edit before fitting. The reported
synthetic runs use the general `system` contract with one output.
Benchmark contracts were unchanged.

The [blind experiment](../scripts/curve_families/blind.py) stages four
separate anonymous requests with the same instructions and training
summaries used in the main trial. The generator, shapes above, case names
and new schedules stay local. Each of the four returned menus will be
tested on every fitted parent. Compare the result of a menu on the problem
that elicited it with the three menus elicited by the other problems.
This uses four calls for sixteen comparisons. No reply is chosen by
performance on the new schedules. Matching by number of proposed slots
does not equalize the number of instantiated terms. These four examples
are a diagnostic, not a general estimate of LLM accuracy.

## Reproduce

Use the environment from the [training rehearsal](PHASE_C_FULL_TRAINING_REHEARSAL.md).
Each stage writes content-checked checkpoints. Repeating a command in the
same directory verifies its inputs and reuses completed work. Changed data,
code or settings need a fresh directory. Reports and scores are local
development artifacts.

~~~bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PUBLIC=artifacts/phase-c-development-final-v2/public
FITTED=output/full-rehearsal-20261220/portable
STUDY=output/family-expansion-20261220
python -m scripts.curve_families.prepare --root "$STUDY" --models "$FITTED" --public "$PUBLIC" --workers 3
python -m scripts.curve_families.run --root "$STUDY" --mode controls --workers 3
python -m scripts.curve_families.continuation --root "$STUDY" --mode controls --workers 3
python -m scripts.curve_families.ablation --root "$STUDY" --workers 3
python -m scripts.curve_families.positive --root "$STUDY/known"
python -m scripts.curve_families.continuation --root "$STUDY/known" --mode synthetic
python -m scripts.curve_families.blind stage --root "$STUDY/blind"
python -m scripts.curve_families.review --root "$STUDY"
~~~

The interactive report, CSV and audit are in `review/`. Select a training
score and open **What 20B receives for this starting model** to inspect
the verified request. The scored curves, results from other policies
and synthetic generating functions stay outside that request. In a live
comparison the audit distinguishes usable replies, valid slots and
whether a selected expression was outside the wide menu after binding.
Different syntax alone is insufficient to establish mathematical novelty.

The control summary digest is
`cad3f40146e8959a3601cbf549bcd23585fecfedafb39a98aeb293a6c4f5be07`.

### Live proposal stage

These are two independent batches. Each uses the existing audited ACES
transport. The benchmark batch has 11 calls. The synthetic batch has
four. Each fixes the model revision, seed 100, temperature 0.2 and a
maximum of 3,584 generated tokens per call. Submit each batch once.
Use `status` to reconcile a lost scheduler response. Fetch after completion.
The scorer refuses partial batches and records failed or invalid replies.
No script authenticates on behalf of the account holder.

~~~bash
python -m scripts.prompt_20b_transport submit --root "$STUDY/20b"
python -m scripts.prompt_20b_transport submit --root "$STUDY/blind/20b"
python -m scripts.prompt_20b_transport status --root "$STUDY/20b"
python -m scripts.prompt_20b_transport status --root "$STUDY/blind/20b"
~~~

After both batches finish, the comparison is local.

~~~bash
python -m scripts.prompt_20b_transport fetch --root "$STUDY/20b"
python -m scripts.prompt_20b_transport fetch --root "$STUDY/blind/20b"
python -m scripts.curve_families.run --root "$STUDY" --mode generated --workers 3
python -m scripts.curve_families.continuation --root "$STUDY" --mode generated --workers 3
python -m scripts.curve_families.review --root "$STUDY" --generated
python -m scripts.curve_families.blind score --root "$STUDY/blind"
~~~

Compare LLM plus small against the three fixed extra shapes and the small
menu. Compare LLM plus wide against the same wide menu without proposals.
The benchmark report with replies goes in `review-20b/`. The synthetic
cross-comparison is in `blind/fits/summary.json`. The artifact retains
every donor, both successes and failures.
