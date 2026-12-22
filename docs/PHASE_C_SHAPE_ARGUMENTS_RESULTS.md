# Using trajectory changes to choose arguments for 20B operations

**22 December 2026 · Automatic equation revision experiment**

Keep the argument selector. With identical GPT-OSS-20B suggestions and
six nonlinear fitting slots it reduced mean forecast NMSE by **43.0%**.
A deterministic operation bank with the same selector was considerably
stronger on these examples. The evidence favors letting 20B suggest
additional operations when needed. It does not establish a benefit from
calling 20B on every equation.

The implementation is a research module. The existing default constructor,
benchmark prompts, datasets and release policy are unchanged.

## Division of work

| Decision | Information and procedure |
| --- | --- |
| Which equation and drivers to inspect | The earlier training-only eligibility and residual analysis supply a parent and a candidate driver pair. The controlled experiment has one equation and two drivers. The standalone selector can search all pairs. |
| Which operation to try | The [20B prompt](../scripts/shape_arguments/operations.py) requests three unary mathematical expressions in T. It shows the public task, parent, driver scales, residual surface and dependency clues. It withholds the generating law, evaluation outcomes and argument menu. |
| Which expression to put inside each operation | The [selector](../scripts/shape_arguments/screen.py) scores the effect of each trial shape on training interval changes. It retains two argument templates per operation. |
| Which terms and coefficients to keep | The [fitter](../scripts/shape_arguments/fitting.py) optimizes each candidate and re-estimates the linear coefficients together for subsets of at most three added or existing terms. The benchmark transfer instead fits a single protected edit. |
| Which result to report | All decisions are saved before assessment. No selection among LLM requests using forecasts. The aggregate weights the three requests equally within an equation, then the 96 equations equally. |

### A successful request and two revealing alternatives

**Equation 019, third request.** 20B returned \(T/(1+T^2)\), \(\sin T\)
and \(\operatorname{erf} T\). Define \(X=\tanh u\), \(Y=\tanh v\).
For sine the first two argument scores were

| Candidate | Fraction of remaining interval error explained at the best trial setting |
| --- | ---: |
| \(AX+BY+CXY\) | 0.91649 |
| \(AX+BY\) | 0.64681 |

The first expression survived the joint fit. After absorbing the training
centering constant into the intercept, the resulting equation was

\[
\dot y=0.12+0.35u-0.31v-0.45y+
0.67235\sin(2.39695X+3.45724Y-3.09869XY).
\]

The coefficients above are rounded. At full precision the forecast NMSE
was \(1.16\times10^{-29}\), compared with 0.06521 for the same three
suggestions on fixed arguments. The first two requests produced ranked
errors of 0.07840 and 0.04557. The three-request mean was **0.04132**.
The initial library could already represent some interaction effects.
The structural gain here came from putting the interaction *inside* sine.

**Equation 037.** 20B offered a Gaussian. The selector put a ratio
\(AY/(1+B^2 X^2)\) inside it. The generating operation was cosine.
The three-request mean fell from 0.04610 to \(1.54\times10^{-8}\).
Forecast agreement on these inputs is compatible with different equations.

**Equation 023.** Fixed arguments did better. Mean NMSE increased from
0.04891 to 0.08436 after ranking. A good local proxy need not identify
the best final subset of terms.

## Derivation of the ranking rule

For a forced scalar parent with fixed decay \(d\), let
\(\Delta_i=t_{i+1}-t_i\), \(a_i=e^{-d\Delta_i}\) and
\(m_i=(1-a_i)/d\), using \(m_i=\Delta_i\) for \(d=0\). If
\(\dot y=-dy+f(t)\), then

\[
b_i=\frac{y(t_{i+1})-a_i y(t_i)}{m_i}
=\frac1{m_i}\int_{t_i}^{t_{i+1}}
e^{-d(t_{i+1}-t)} f(t)\,dt.
\]

This uses both endpoints in **training only**. The unknown intercept
and linear input gains produce columns \(N\) of normalized integrals.
With linear interpolation their integral is known. Form a trial column
\(p\) in the same way for \(h(g_\eta(X,Y))\) using three quadrature nodes.
Scale rows by \(W_{ii}=m_i/\sqrt{E n_e}\) with \(E\) events and \(n_e\)
intervals in the event. Project out the column space of \(WN\), letting

\[
r=(I-P)Wb,\quad z=(I-P)Wp,\qquad
S(z)=\frac{(r^\top z)^2}{\|r\|^2\|z\|^2}.
\]

**What is guaranteed.** For fixed columns with nonzero residuals the
least-squares residual after adding one signed gain is
\(\min_c\|r-cz\|^2=\|r\|^2[1-S(z)]\), by substituting
\(c=r^\top z/\|z\|^2\). This proves that the highest score maximizes the
reduction in this weighted interval loss over the finite probes. The gain
calculation is implicit. Ranking uses a linear projection and discrete
probes before nonlinear coefficient fitting. A flat or collinear column
contains no information for this ranking.

**A sufficient separation condition.** Normalize each nonzero projected
probe to a unit vector. Suppose a correct template has a probe \(v\) with
\(r=cv+e\) and \(|v^\top w|\le\rho<1\) for every competing unit probe \(w\).
If \(2\|e\|<|c|(1-\rho)\), the correct template ranks first in exact
arithmetic. Indeed, \(|r^\top v|\ge|c|-\|e\|\) while
\(|r^\top w|\le|c|\rho+\|e\|\). For the implementation the gap in squared
scores must also exceed numerical and rounding tolerances. The error
term includes grid approximation, observation error, parent misspecification
and effects from other omitted terms. This condition is sufficient and
can fail even with noiseless data. Duplicate drivers can give \(\rho=1\).

**Limits of this argument.** The identity concerns one additional
direction with freely refitted linear gains. Whole-event rollout loss,
protected constraints, local nonlinear solver accuracy, competition among
terms and multiple missing effects all lie outside that guarantee.
The three-point integral is an approximation. Scores are preferences for
spending a budget. They are neither posterior probabilities nor proofs
that a lower-ranked family is impossible.

### Algorithm

1. Build interval evidence and a rank-revealing SVD basis of the adjustable
   columns once. For a simulated parent use the local adapter described below.
2. Read a checked expression in the scalar placeholder T with at most one
   extra coefficient C. Reject unsupported identifiers or operations. Keep
   unsupported slots in the accounting. Never execute generated code.
3. For each driver pair, standardize the coordinates and apply tanh. Try
   the five single terms \(X,Y,X^2,Y^2,XY\), all ten two-term sums, the
   sum with interaction, and both orientations of a ratio with one squared
   term in the denominator. Coefficients can be signed. Maintain at most
   three internal fitted coefficients in the combined expression.
4. For each allowed template, compute its maximum score over fixed trial
   directions and scales. Check the expression domain. Prefer fewer
   internal coefficients on numerical ties and then a fixed order.
   Preserve alternative driver pairs on ties in the standalone interface.
5. Save two candidates per proposal and seal the assignment. In the
   primary experiment use a common continuous fitting procedure whose
   starts are independent of the best grid points. Refit the linear gains
   for each eligible subset. After selection, roll out from the observed
   start using only supplied future inputs.

For \(n\) intervals, \(p\) adjustment columns with \(p\le n\), \(q\)
quadrature points, \(D\) input pairs and \(B\) trial settings summed over
all operations for one pair, the dense projection costs
\(O(np^2 + D B n (q L+p))\), where \(L\) bounds expression evaluation
cost per node of the quadrature. There is also the cost of forming the
parent evidence. Reuse the template bank for a pair and process operations
in batches. A scalar operation without C uses 1,448 trials. An extra C
uses four settings and omits the three-coefficient argument, yielding
4,896 trials. The full pair search has \(D=\binom{k}{2}\) for \(k\) drivers.
The primary comparison and existing variants use \(D=1\). A separate
check below uses six pairs. Arbitrary expression trees, unobserved
trajectories and unrestricted multivariate arguments remain open.

## Forecast evidence

We fixed the [plan](PHASE_C_SHAPE_ARGUMENTS_PLAN.md) and
[controls](PHASE_C_SHAPE_ARGUMENTS_CONTROLS.md) before analyzing the
responses. Each of 24 independent blocks shared training inputs and
coefficient draws across four equation types. The outer operations were
balanced across blocks. Each equation had ten training schedules and 24
new schedules. Starts were zero, the parent decay was known, and the
training data were noise free. These are controlled simulations, separate
from the 28 benchmark variants.

For each equation, divide every post-start prediction error on the new
schedules by the standard deviation of the pooled **training** observations,
square and average. Each schedule has the same number of samples. The
resulting NMSE uses a common scale for every method and request on that
equation. The fitting stage sees none of the new observations.

| Operation source and argument assignment | Mean forecast NMSE | Median across equations | Screen CPU seconds | Profile and subset CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Initial 48 columns | 0.018709 | 0.007978 | — | — |
| 20B, random pair of templates | 0.014290 | 0.006669 | 0 | 0.32 |
| 20B, weighted sum and product | 0.012108 | 0.004453 | 0 | 0.32 |
| 20B, ranked | **0.006896** | 0.001353 | 0.21 | 0.33 |
| Other cases’ 20B operations, ranked | 0.007748 | 0.002198 | 0.21 | 0.34 |
| Three preset operations, fixed | 0.008096 | 0.001307 | 0 | 0.28 |
| Three preset operations, ranked | 0.000413 | 0.0000144 | 0.07 | 0.29 |
| Three presets and 20B, one argument each | 0.000360 | 0.00000488 | 0.27 | 0.31 |
| 41-operation bank, best argument per operation | **0.000126** | \(3.31\times10^{-11}\) | 8.07 | 0.37 |
| Top three bank operations and three from 20B | 0.000134 | \(6.32\times10^{-8}\) | 8.26 | 0.34 |

All expansion methods receive six slots and at most 160 nonlinear
evaluations per slot. An unsupported slot is spent. Up to 26,290 subsets
of at most three terms from the 48 initial and six new columns compete.
These are equal fitting caps. Actual screening costs, inference costs,
early exits, usable slots and solver work differ. Local CPU measurements
exclude preprocessing and inference and charge shared computations to
each applicable method. A complete 20B call averaged 4.03 seconds of
recorded provider time. The bank screens all 41 operations and can be
more expensive than a 20B request on an already running GPU.

The primary paired difference was −0.005212, with descriptive 95% block
bootstrap interval [−0.007836, −0.002807]. The margin for a practical
change was the greater of 0.0001 and 5% of the smaller NMSE. Ranking
beat fixed arguments on 64 equations, tied on 25 and lost on seven.
Against random arguments the counts were 82, 12 and two.

To isolate the effect of matching 20B’s suggestions to the individual
equation, we shuffled requests across blocks three ways and kept the
recipient’s training data for ranking. The difference was −0.000852
[−0.002631, +0.000970] with 40 lower, 24 near ties and 32 higher.
The matched operations did not have a clear advantage in this test.
The resampling intervals condition on the realized suggestions and
shuffles. The shared donor pool limits independent inference.

| True expression relative to the menus | Equations | 20B ranked | 3 preset ranked | 41 ranked | 41 and 20B, three slots each |
| --- | ---: | ---: | ---: | ---: | ---: |
| In the three presets and argument menu | 27 | 0.007175 | \(1.17\times10^{-26}\) | 0.00000811 | 0.00000609 |
| In the broader bank and argument menu only | 27 | 0.002495 | 0.000493 | 0.00000035 | 0.00000058 |
| Operation outside both, argument available | 18 | 0.016743 | 0.000718 | 0.00005686 | 0.00002984 |
| Nested argument withheld | 24 | 0.004147 | 0.000558 | 0.000452 | 0.000505 |

Availability refers to the listed expression as one new term. The two
unlisted operations are \(\log(1+T^2)\) and \(1/\sqrt{1+T^2}\).
The reader can evaluate both if proposed. The three presets are
\(\sin T,\tanh T,\exp(-T^2)\). A top-six shortlist can miss an available
operation. Other expressions may approximate or reproduce it.

### Was the operation or the argument the bottleneck?

After locking the estimates, supplying the correct operation alone
gave the correct argument first in **72/72** representable equations.
Fitting that single selected template gave mean NMSE below
\(4\times10^{-23}\) in each representable group. For the 24 nested
cases, the true operation alone gave 0.001718. Supplying the entire
true family with coefficients unknown gave \(1.51\times10^{-21}\)
across all 96. These controls isolate achievable numerical accuracy.

Of 286 completed requests, seven contained an identical operation tree
after spelling normalization. Allowing redundant exterior factors and
offsets raised the count to 18, of which 14 had an available argument.
The counts are conservative. For example, they do not capture every
equivalence under rescaling inside a function. A proposal can also spend
a coefficient on a redundant amplitude, leaving less room for its
argument. A low prediction error alone cannot resolve these issues.

### Exploratory competition instead of reserving slots

After viewing the primary results, we let 20B’s three best argument
assignments compete with the six leading bank operations on the same
pre-fit score. The [replay](../scripts/shape_arguments/competition.py)
retained six distinct operations, ignoring a redundant outer multiplier
or additive constant. It reused the sealed profiles and repeated joint
training selection. No extra 20B calls, training retries or decisions
based on individual forecast errors were used.

20B won a fitting slot in **101/288** requests. A term from those slots
survived in **27/288**. Mean NMSE was 0.00011890 versus 0.00012604 for
the bank alone. The paired difference interval [−0.00002114,
+0.0000000244] includes zero. **One practical win and 95 near ties**
provide little basis for a general improvement claim.

Equation 059 accounted for most of this difference. The true outer
operation was \(1/\sqrt{1+T^2}\) with a quadratic argument. In its
third request, 20B suggested \((T^2+1)/(T^2+4)\). The selector chose
\(AX^2+BY^2\) and the fitter used the result together with an error
function and tanh. Across all three requests, NMSE fell from 0.000867
to 0.000198. Across the remaining 95 equations, the means were
0.00011824 and 0.00011807. This case motivates further testing on
unseen operations. The competition results are exploratory.


## What transfers to existing training problems?

The [transfer check](PHASE_C_SHAPE_ARGUMENTS_TRANSFER.md) used every
eligible training packet in the earlier study. Of 28 variants, **11**
had a compatible terminal differential output. Eight had multiple
targets, four used a different graph representation, four needed
checks for fixed context, and one lacked a terminal differential
output with self-dependence. Several variants share training data,
leaving **six distinct data panels**. No benchmark validation or test
results were read.

For a nonlinear parent we used the [local response of the integrator](../scripts/shape_arguments/bridge.py).
Write \(\hat y_{i+1}=F_i(\hat y_i)\) for a complete RK4 interval with
the upstream trajectory fixed, \(A_i=\partial F_i/\partial y_i\),
and \(B_i(p)\) for the derivative of the step with respect to a gain
on candidate rate \(p\). To first order the perturbation obeys

\[
\delta y_{i+1}=A_i\delta y_i+B_i(p).
\]

Use \(r_{i+1}-A_i r_i\) as the response for \(r_i=y_i-\hat y_i\).
Apply the same difference to the sensitivities of the existing gains.
Project those contributions out, then compare the remaining response
to the projected \(B_i(p)\). The trial arguments use supplied inputs
and parent simulations, including simulated latent states. The measured
post-start output is used to score training residuals only. A training
polynomial approximation nominates a driver pair. We sampled at most
32 intervals per event.

Each variant received one 20B request, using 37,494 recorded tokens in
total. Here we fixed the chosen inner coefficients at their trial values
and fitted the outer gain and the previously adjustable output gains
from two starts. The original model and its refit remained available.
Each arm could keep **one** added term under the existing numerical,
domain, graph and intervention checks. There were 392 distinct starts
after sharing identical fits. Of 66 ranked 20B slots, 22 fell outside
the protected runtime or its allowed range, and two were unavailable.

| Method | Mean training NMSE over 11 variants | Equal weight per distinct panel |
| --- | ---: | ---: |
| Parent | 0.016382 | 0.015093 |
| Refit without new terms | 0.016374 | 0.015077 |
| Three presets, fixed | 0.016027 | 0.014750 |
| Three presets, ranked | 0.015974 | 0.014694 |
| 20B, fixed | 0.016090 | 0.014815 |
| 20B, ranked | **0.015705** | **0.014447** |
| Three presets and 20B, one argument each | 0.015964 | 0.014685 |

Ranked 20B retained an edit in ten variants. Compared with fixed 20B,
eight variants had strictly lower NMSE and three tied exactly. Five
improved by the practical margin. Event-level differences were mixed,
with 97 lower, 48 identical and 31 higher errors among 176 training
curves, counting repeated variants. Replaying all 176 per arm with
post-start observed outputs masked reproduced the trajectories. Doubling
integration substeps from eight to sixteen changed predictions by at
most \(2.3\times10^{-7}\) output standard deviations. This checks how
the code runs. Predictive transfer to new events remains untested here.

### Example with a simulated latent state

On the named CSTR-hard parent, the selected pair was temperature \(T\)
and an existing latent state \(z\) driven by the feed concentration
deviation, \(\dot z=g(C_f-1)-e^r z\). The proposal's scalar placeholder
has been renamed \(s\) here to distinguish it from temperature. With
rounded coefficients the new contribution was

\[
\begin{aligned}
X&=\tanh((T-365.131295)/15.1224394),\\
Y&=\tanh((z-1.75757078)/30.8288875),\\
s&=-2.5X^2+5Y^2,\\
h(s)&=s^3+0.5s^2-2s+1,\\
\dot T&=f_{\rm parent}(T,\ldots,\hat\theta)
            +0.20414848\,[h(s)-h(0)].
\end{aligned}
\]

20B supplied \(h\). The algorithm selected \(X,Y,s\) before fitting
and the optimizer estimated the outer gain along with the adjustable
parent gains. From the same operation suggestions the fixed policy
chose \(\sin(s)e^{-s^2}\) with \(s=-2.5X-5Y\). Training NMSE was
0.00091102 for the original, 0.00081488 after refitting, 0.00078404
with fixed arguments and 0.00061115 with ranking. Fourteen events
improved over fixed arguments and two got worse. Ranked presets alone
achieved 0.00061357, so a distinctive advantage for the cubic is
unproven. The latent variable is simulated throughout.

## How general is the selector?

The [standalone selector](../scripts/shape_arguments/nominate.py) accepts
training trajectories, scaling, a scalar parent with fixed decay and
three operation strings. It can also read an optional driver pair.
Without one it checks all distinct unordered input pairs. It returns
the best two templates per operation and pair, reports tied pairs and
identifies unsupported or uninformative expressions. This step needs
no model service or nonlinear optimizer. The same scoring function
accepts interval evidence from a different parent linearization. No
case name, variable name, expected law or domain label directs the
ranking.

After renaming all signals we changed time to \(2t\), decay to \(d/2\),
the response to \(8y-2\) and each input to a differently scaled and
shifted version with corresponding centers and scales. Holding operations
and driver order fixed, **all 846 rankable suggestions** retained both
chosen templates. The maximum score change was \(6.22\times10^{-15}\).
The same 12 invalid or unsupported suggestions were excluded. This
tests the selector under a consistent change of units. The LLM did
not reread the renamed packets.

In a supplementary [four-input stress test](../scripts/shape_arguments/stress.py)
we supplied the true outer operation for each of the 72 representable
cases. We hid the driver names, added two irrelevant inputs and
considered all six pairs. We counted a template as recovered only if
the driver pair and the inner expression both matched. Ties count at
their worst rank. The results are counts out of 72 in each row.

| Condition | True pair uniquely first | Correct pair and template first | Correct pair and template in top two |
| --- | ---: | ---: | ---: |
| Original inputs | 72 | 72 | 72 |
| 1% output noise | 72 | 72 | 72 |
| 5% output noise | 72 | 72 | 72 |
| Decay assumed 20% low | 72 | 72 | 72 |
| Decay assumed 20% high | 72 | 72 | 72 |
| Both inputs at 15% amplitude | 72 | 69 | 72 |
| Reduced amplitude and 5% noise | 60 | 49 | 57 |
| Second input changed to \(0.95u+0.05v\) | 69 | 52 | 60 |
| Correlated inputs and 5% noise | 68 | 48 | 58 |
| One decoy is an exact copy of the first input | 0 | 0 | 72 |

Noise is independent Gaussian observation error with standard deviation
given as a fraction of the training output standard deviation. The
simulation shares one seeded noise pattern per block across conditions.
All duplicate-input cases preserved both tied pairs. Keeping alternatives
can protect against ambiguity. These results are conditional on knowing
the operation, with no additional fitting, and do not establish recovery
in general coupled or partially observed systems.

## Numerical audit and reproducibility

Of 288 synthetic requests, 286 completed with 604,630 known tokens.
Two requests were interrupted on ACES, the third for equation 014 and
the second for 062. They remained charged against the design, with
unknown token usage and no retry of either request. Of 864 operation
slots, 846 ranked, 11 were invalid, one was unsupported and six were
missing. The 20B-only policies fell back to the initial library on
the two interrupted requests. Omitting both affected blocks left
88 equations and changed the fixed and ranked means to 0.012681 and
0.007273, with 59 practical wins, 22 ties and seven losses.

All primary and prespecified control forecasts were finite. The
[audit](../scripts/shape_arguments/precision.py) compared 32- and
64-node quadrature with independent RK4 integration. Three fixed-argument
fits on equations 007, 056 and 088 showed sensitivity exceeding 0.01
output standard deviations. Large terms with coefficients exceeding
\(10^{15}\) nearly canceled. We used 50-decimal-digit forcing evaluation
to investigate these cases without refitting. The independent means
were 0.012100 and 0.006896. Domain checks can detect particular
singularities but do not prove validity on a continuum.

To replay a single assignment from the portable report, run the
following command in the checkout using the included packet.

~~~sh
python -m scripts.shape_arguments.nominate /path/to/example.json output/argument-example
~~~

See the [archive guide](../scripts/shape_arguments/archive.md) for the
schema, exact arrays, model coefficients and how to recompute a forecast
score. For a full local replay the commands below require the existing
cached requests, frozen training parents and sealed experiment directories.
Provider receipts and training packets are kept outside version control.

~~~sh
H=output/20b-shape-arguments-20261222
R="$H/study"
parents=output/family-expansion-20261220
python -m scripts.shape_arguments.run rank "$R" --workers 4
python -m scripts.shape_arguments.run fit "$R" --workers 4
python -m scripts.shape_arguments.assessment "$R" --workers 4
python -m scripts.shape_arguments.metrics "$R"
python -m scripts.shape_arguments.audit "$R" --workers 3
python -m scripts.shape_arguments.precision "$R" --workers 3
python -m scripts.shape_arguments.competition "$R" --workers 4
python -m scripts.shape_arguments.competition_review "$R" --workers 3
python -m scripts.shape_arguments.stress "$H/sensitivity" --workers 2
python -m scripts.shape_arguments.portability "$R" --workers 4
python -m scripts.shape_arguments.transfer rank "$H/transfer" "$parents" --workers 3
python -m scripts.shape_arguments.transfer fit "$H/transfer" "$parents" --workers 3
python -m scripts.shape_arguments.transfer_review "$H/transfer" "$parents"
python -m scripts.shape_arguments.bundle "$H" "$parents"
python -m scripts.shape_arguments.report "$H" --with-note
~~~

**Decision.** Keep the ranking step for this class of equation. Under
a generous screening budget the broad bank is the stronger starting
point. Let new proposals compete for available fitting slots when
needed. A policy that decides when to pay for 20B using a training
diagnostic still needs evaluation on new equations. The broad bank's
higher cost and the limitations of the argument menu are separate
questions from the quality of the fitting stage.
