# What does a second latent-state hypothesis buy?

Development study · 24 December 2026 · T2 · Qwen3.8-27B

**Use the second proposal for breadth. Ask for a contrast if the
scientific objective calls for one, and let the runtime check whether
an actual contrast exists.** The word “competing” and an instruction
to make a different prediction helped on the original four equations.
That advantage disappeared on a wider library. The main constraint on
the old 2/25 result was how few predictions the runtime could express.

Qwen did suggest nonlinear equations outside the comparison library.
It could even propose nonlinear removal without a template. On this
development study, adding candidates to the existing training search
gave **no meaningful improvement on the eight frozen graphs**.
Keep the current choices available during expansion.

The local interactive report is
`output/hypothesis-expansion-20261224/review/REPORT.html`. It includes
the hypotheses, their equations, falsifying examples, and observed
and fitted trajectories. The full experiment is replayable from the
pinned journals using the commands below.

| Question | Finding |
|---|---|
| Did both hypotheses have to work? | Yes. Both needed compatible equations with no member in common. Good fit was a separate test. |
| Is the instruction better than adding a second candidate? | With four equations the two joint prompts yielded 5 versus 1 disjoint pairs out of 56. With the broad menu each yielded 27. |
| Did a second slot help? | The competing prompt and full menu gave a usable training fit in 62 of 64 applications, up from 50 using only the first candidate. |
| Can Qwen supply a new family? | On nine hard claims, three qualified without a balance template, five with it, seven with an additional mathematical condition. |
| Did the new equations preserve the interpretation? | Sometimes the words described saturation or two stages while the equation implied unbounded growth or one stage. |
| Could the realizations be distinguished experimentally? | Two realizations can predict different timing ratios, even after adjusting their amplitude and speed. T2 lacks the isolated measurement. |

**Suggested division of labor**

1. Ask for two physical hypotheses and explicit predictions. Preserve
   both responses even when they fail to make a useful pair.
2. Translate each prediction into a set of compatible equations. If no
   current equation works, check the mathematical obstruction before
   spending any fit budget. Ask the LLM for expressions satisfying the
   derived constraint, or for a whole new rate when the original class
   cannot express the claim.
3. Recheck the returned equations with the same mathematical tests.
   Record unsupported, contradictory and unresolved claims separately.
   Verify that the verbal explanation also matches before attributing
   physical meaning. The present implementation checks three formal
   predictions and does not automatically verify arbitrary prose.
4. Fit each distinct graph–equation combination once, keeping the
   original choice. Select on training evidence. If two hypotheses make
   separable predictions, name the observable and the conditions that
   would distinguish them. If both miss or the data cannot decide,
   report that outcome.

## What 2/25 and 4/25 counted

A reply described **two** possible meanings of an unobserved state in a given
pathway. For each it predicted onset, the response to doubling a sustained
input, and the behavior immediately after a pulse. A name supplied by Qwen
alone carries no score. The original library combined one or two stages
with a proportional or saturating input response.

Let $S_A$ contain all equations agreeing with every specified prediction
for explanation A, and define $S_B$ similarly. A pair counted only if
$S_A\ne\varnothing$, $S_B\ne\varnothing$ and
$S_A\cap S_B=\varnothing$. If A allows either one-stage law and B only the
one-stage saturating law, both have equations but one law can satisfy
both. The pair fails. If A requires proportionality and B requires
saturation, all else equal, the pair passes. Neither result establishes
agreement with data.

In the [original study](PHASE_C_LATENT_PREDICTIONS.md), 25 of 28 requests
returned complete pairs. Three reached the generation limit. Here the
denominator is the 25 complete replies throughout.

| Same 25 responses | First has an equation | Either does | Both do | Overlap | Both, disjoint | Individual hypotheses with an equation |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 6 | 10 | 2 | 0 | 2 | 12/50 |
| Review without feedback | 11 | 14 | 5 | 3 | 2 | 19/50 |
| Review with feedback | 14 | 22 | 9 | 5 | 4 | 31/50 |

The two additional disjoint pairs after feedback each involved leaving
one prediction unspecified. The number of fully specified pairs fell
from 25 to 10. The initial replies already gave conflicting predictions
in 24 cases. The bottleneck was finding equations consistent with the
claims. Counting any usable candidate instead, the second slot rescued
4 replies initially and 8 after feedback. The second slot also consumed
generation budget. This comparison alone cannot isolate the instruction.

The four distinct pairs after feedback produced four different numerical
checks on the eight frozen graphs and three on the five additional
graphs. In one of these seven training checks exactly one side matched
the selected observation within 0.05 training standard deviations. That
happened on three development validation checks. An exclusive match
concerns one measurement. A physical interpretation still requires
independent evidence.

## Does asking for competing explanations help?

The [matched comparison](PHASE_C_HYPOTHESIS_EXPANSION_PAIRS.md) used
Qwen3.8-27B with seven public roles, four new seeds (102–105) and two
decoding modes. The new comparison has **56 matched opportunities per
condition**. Every block requested two hypotheses. Both joint requests
shared the original schema and 4,096 generated tokens. The neutral request
removed both “competing” and the instruction to try to give a different
prediction. Two independent contexts each had 2,048 generated tokens.
Only the comparison of the two joint requests holds context count fixed.

| Request | Complete pairs | Explicit disagreement | First expressible | At least one | Both | Both, disjoint | Expressible slots out of 112 requested |
|---|---:|---:|---:|---:|---:|---:|---:|
| Competing | 54 | 52 | 12 | 20 | 7 | **5** | 27 |
| Two, neutral | 54 | 50 | 11 | **22** | 5 | 1 | 27 |
| Two independent calls | 53 | 43 | 12 | 21 | 2 | 0 | 23 |

A truncated joint answer loses both slots. For independent requests,
a completed slot is retained even if its partner is truncated. Actual
generated token totals were 74,008, 76,784 and 74,710 in table order,
with 79,144, 78,584 and 157,168 input tokens. The independent comparison
pays for two prompts and is less flexible about how to divide the output
budget.

* In 50 blocks the two joint prompts tied on the disjoint-pair test.
  Only the competing prompt succeeded in five and only the neutral
  prompt in one. Among 52 blocks in which both completed, this was four
  versus one. The five successes represent four different equation-set
  comparisons in three public roles. Three came from the same role.
* All six disjoint pairs in the joint conditions came from low reasoning
  mode. With thinking disabled, both joint prompts made different
  predictions in all 28 new blocks and produced no expressible pairs.
  A different decoding setting can matter more than the adjective.
* The 28 historical blocks, with competing responses reused and the
  other conditions newly generated, yielded 2, 0 and 2. Pooling old and
  new yields 7, 1 and 2 out of 84 per condition. The earlier prompts
  motivated the experiment, so the new 56 remain the primary comparison.

### What if we merely combine the same ideas?

We [reassigned the second answers](PHASE_C_HYPOTHESIS_EXPANSION_PAIRING.md)
among complete new replies within each role, mode and condition. This
keeps the generated candidates exactly fixed. Uniformly permuting the
second answers gives the middle column. The best possible assignment
uses each candidate once.

| Same pool of completed answers | Original disjoint pairs | Random pairing, exact mean | Best pairing |
|---|---:|---:|---:|
| Competing | 5 | 4.58 | 7 |
| Two, neutral | 1 | 0.75 | 2 |
| Two independent calls | 0 | 0.50 | 1 |

The advantage largely persists when the partners change. The data are
consistent with a difference in *which* responses Qwen suggested for
each role and slot. They offer little evidence that it planned a
particularly good match between the two answers in a single reply.
A separate check pairing first answers from different neutral seeds gave
four disjoint combinations among 168 ordered pairings, all for one
role. These combinations reuse the same responses.

### Does the second candidate help on the actual data?

We applied each new request to every linked frozen graph, giving 64
opportunities per condition. This repeats the same fitted equations,
so these are not 64 independent experiments. A first-slot choice was
available 16, 16 and 14 times, respectively. Allowing the second slot
increased availability to 24, 26 and 30. Where a first-slot choice
existed, training selection across both slots gave a practically lower
validation NMSE in **3 of 16** competing cases, with 13 near ties.
All 16 neutral and 14 independent comparisons were near ties.
These availability subsets differ. This does not establish overall
forecast superiority. The primary competing replies yielded four unique
measurement comparisons on frozen graphs. Exactly one side matched twice
in training and twice on development validation.

**A concrete case selected after scoring.** On the named, perturbed
T2-easy pathway $I\to z\to U$, seed 104 in low reasoning mode,
Qwen contrasted a finite capacity with proportional activation.
Both mechanisms start continuously and decline after shutoff. Their
responses to a doubled step differ. In normalized positive deviations
the two compatible equations are
$\tau\dot z=g x/(1+x)-z$ and $\tau\dot z=g x-z$.

| Model | Training NMSE | Validation NMSE | Predicted maximum of $U$ on `val_001` |
|---|---:|---:|---:|
| A · saturating | 0.083740 | 0.039303 | 5.837 |
| B · proportional | 0.008618 | 0.007047 | 7.145 |

The observed maximum in the selected window (154.19–213.38) was 7.125.
Only B matched. Both missed the corresponding training measurement
under the preset tolerance. The common forecast ranking and the local
measurement answer different questions. The original four-way training
search already selected B here. The paired reply made the contrast
interpretable, without improving that search's winner.

## What the library, Qwen and the runtime each supply

The constructor takes a signed link between a driver and a quantity in an
existing graph. For the [first expansion](PHASE_C_HYPOTHESIS_EXPANSION_DESIGN.md)
it supplies one or two stages, a gain, a time scale, and the interface

$$
\tau\dot z=a(|x|)(gF(x)-z), \qquad h=R(z)+D(x).
$$

Qwen decides the stage count and supplies the four functions. A two-stage
choice cascades two identical relaxations at twice the rate. A signed
extension handles departures below the starting level. The deterministic
control combines 96 choices, offering one simplest compatible example per
request. The LLM receives no list of those choices. It receives the public
role and original claim, with no measurements, names of benchmarks, fitted
coefficients or validation feedback. Both procedures have access to the
*form* of the differential equation. This tests mathematical expressions
inside a supplied class. It does not establish that Qwen invented that
class, or that the proposals recover the actual physical states.

The [feasibility proof](PHASE_C_HYPOTHESIS_EXPANSION_CERTIFICATE.md)
establishes that only **16 of 38** previously unsupported individual
claims can be realized under these assumptions. The control covers all
16. Twelve other claims include a jump at just one end of a pulse, one
requires unchanged output from a strictly increasing function, and nine
need different dynamics near zero. These are limitations of the interface
and the interpretation of the test. A small example illustrates why.

If the effect has an instantaneous component and the stimulus turns off,
the effect can jump *and then* remain stationary. The original question
listed “jump” and “stationary” separately. We gave jumps precedence
at both edges when certifying equations and also report a sensitivity
check using the slope after shutoff. Similarly, a doubling prediction at
one chosen dose may fail as a statement about every positive dose. Only
the universal test counted in the registered comparison.

No numerical solver is needed for these structural checks. The runtime
parses a bounded rational grammar, checks every denominator and verifies
monotonicity and predictions by exact arithmetic. A sufficient proof can
fail to decide a valid proposal. Such an answer is recorded as unresolved.
Changing a time unit or absorbing a constant into a free gain does not
constitute a new shape. Shape equivalence here removes these simple
rescalings. It cannot establish general equivalence of dynamical systems.

### First expansion with original predictions held fixed

The 38 unsupported claims come from the original 50 hypotheses. Two
requests were identical, giving 37 distinct tasks. A proposal counts
directly only if it works on the assigned claim. The last three columns
below also allow reuse of a successful equation on a different claim.

| Source | Direct certificates out of 38 | Different laws supplied | Expressible out of 50 after reuse | At least one out of 25 | Disjoint pairs out of 25 |
|---|---:|---:|---:|---:|---:|
| Original library | 0 | 4 | 12 | 10 | 2 |
| Deterministic selection | 16 | 5 | 28 | 20 | 7 |
| Qwen, low reasoning | 9 | 4 | 24 | 17 | 6 |
| Qwen, thinking disabled | 1 | 1 | 14 | 12 | 2 |
| Qwen, pool both settings | **10** | **5** | **26** | **19** | **6** |

Low reasoning gave eight certified replies on 37 unique tasks. The other
mode supplied one additional success. Pooling costs an extra request per
unique task. In low reasoning mode 15 slots reached the output limit and
14 contradicted a stated prediction. With thinking disabled one was cut
off, nine fell outside the grammar and 27 contradicted a prediction.
Rechecking unambiguous variable spellings, a unit stimulus and a 21-point
grid gave no further successes. If the shutoff question asks about the
slope immediately *following* the jump, the pooled count becomes 11.

Two Qwen forms lay **outside the 96 combinations** even after removing
simple rescalings. Let $s(v)=v/(1+v)$ for nonnegative arguments.

| Proposed mathematical model | Predicted behavior | Limit of the interpretation |
|---|---|---|
| $\tau\dot z=gx-z,\ h=z+z^2$ | Nonzero initial slope, more than doubling at steady state, decay after shutoff | The quadratic output contradicts the linear output in one of Qwen’s verbal descriptions. |
| $\tau\dot z=g\,s(x)-z,\ h=s(z)+s(x)$ | An immediate effect and a slower effect, a bounded response, jumps at both edges | Evidence for this pattern alone cannot determine the physical location of the delay. |

In the first example Qwen described a putative effect-site insulin
concentration. Its original numerical prediction said **more than**
doubling, even though its explanation specified a linear effect with
first-order distribution. The returned equation preserved the prediction.
It would be misleading to use this as validation of the verbal hypothesis.

On the original graph for each claim, the two generators together added
28 distinct graph–equation fits. Twelve of 18 on frozen graphs and nine
of 10 on the additional graphs passed the numerical checks. Six failed
fits and one domain warning are included. Qwen alone contributed eight
attempts on the frozen graphs, six usable, and five attempts on the
additional graphs, four usable. None replaced the best of the original
four by training loss. With Qwen's expansion six unique comparisons on
frozen graphs had two numerically usable sides. One side alone matched
the prespecified measurement once on training and twice on validation.

As a separate check we retried the six failed fits from weaker gain
values, charging the earlier attempts against the same budget. All six
returned finite results, none better than the incumbent. No retry
changed the official choices. The results illustrate why numerical
failure and an analytically impossible prediction need separate labels.

## A failure that requires changing the mathematical assumption

The [secondary experiment](PHASE_C_HYPOTHESIS_EXPANSION_LOSS.md)
tests the nine claims that require a flat onset, an immediate decline
after a pulse, and an increase at most twofold under a doubled input.
With linear decay, a flat onset in one stage requires an observation
slope of zero at the origin. For regular rational maps, the output
then grows at least quadratically near zero. Adding a second serial stage
instead leaves the last stage still rising when the pulse stops.

We supplied a more general one-stage balance

$$
\tau\dot z=gF(x)-B(z),\qquad h=R(z).
$$

For $F,R,B$ with leading powers $p,q,r$ at zero, the steady
response scales as $x^{pq/r}$ near zero. A flat onset requires
$q\ge2$, and at most doubling requires $pq\le r$. **Removing
the state more slowly near zero** can now make these compatible.
For example, on positive magnitudes take

$$
F(x)=x/(1+x),\quad B(z)=R(z)=z^2.
$$

The onset is flat because $R'(0)=0$. At shutoff
$\tau\dot z=-z^2<0$. At steady state $h=gx/(1+x)$, which grows
less than twofold. Replacing $F(x)$ by $x$ gives exact doubling.
The runtime uses odd extensions on signed deviations. These are
deterministic witnesses, supplied separately from Qwen.

For a sufficient check at all amplitudes let $t=F(2x)/F(x)$, and let
$u<v$ denote the two equilibria. Then $B(v)/B(u)=t$. If
$R^r/B^q$ is nonincreasing and $t^q\le2^r$, it follows that
$[R(v)/R(u)]^r\le t^q\le 2^r$. A strict inequality at either step
gives less than doubling. The reversed and equality cases work
similarly. The runtime also looks for exact counterexamples using rational
bounds on the two equilibria. Cases left undecided are kept separate.

### What Qwen supplied

All 18 requests returned. The plain condition gave the equation class and
the original claim. The guided version added the general leading-power
test above. It did not include a solution. Both used the same role, seed,
decoding mode, output schema and cap.

| Condition | Certified on the assigned claim | Declined | Distinct certified laws | Distinct laws beyond the two controls |
|---|---:|---:|---:|---:|
| Plain Qwen | 5/9 | 4 | 3 | 2 |
| Guided Qwen | 7/9 | 2 | 2 | 1 |
| Deterministic witness | 9/9 | 0 | 2 | 0 |

Two cases changed from decline to pass with the hint. None changed in
the reverse direction. Some declines included formulas. We respected the
explicit decline. For example, one guided answer supplied the correct
structure and explanation yet chose “decline”. All 12 explicit proposals passed the mathematical check. The hint increased coverage on this small set while
yielding fewer mathematical forms.

The most frequent new law in the guided condition (six successful
requests) was

$$
\tau\dot z=gx-z^3,\qquad h=z^2\quad(x,z\ge0).
$$

Qwen chose the cubic loss and quadratic readout. They were absent from
the paired control as a combination. The steady response is
$(gx)^{2/3}$. Doubling multiplies it by $2^{2/3}\approx1.587$.
A second law in the plain condition used $F(v)=v$, $B(v)=v^2$ and
$R(v)=v^2/(1+v)$, giving a steady response $gx/(1+\sqrt{gx})$.
Neither steady response has a finite upper limit. They both meet the
sub-doubling prediction, but they would fail a claim of a true plateau.

This distinction matters on one anonymous pathway. Its original name
suggested saturable degradation. Its three stated predictions did not
actually require saturation. We added a **post-hoc descriptive check**
for every accepted formula, independent of its name. A regular monotone
rational map is bounded at infinity if and only if its numerator degree
is at most its denominator degree. With unbounded loss, the steady
memory contribution is bounded exactly when its drive or readout is
bounded. Any additive direct path must be bounded too. This extra check
had no influence on the requests, certification or ranking.

### Numerical consequences

Pooling all certified Qwen equations from these two stages makes
35/50 original hypotheses expressible. Of 25 original pairs, 22 have
at least one equation and 13 have two expressible explanations. Of
those 13, **12** have disjoint sets of equations.

The deterministic expansions together make 37/50 original hypotheses
expressible, with 23/25 pairs offering at least one candidate and
13/25 offering two disjoint sets. This compares with 12/50, 10/25
and 2/25 initially. We held the original qualitative predictions fixed.

There were 22 distinct graph–law fits across the three secondary
conditions after deduplication. All produced trajectories and passed
the numerical checks. The control and guided conditions reached all
eight frozen graphs. Plain Qwen reached six. **No balance displaced
the original choice on a frozen graph.** The mean development
validation NMSE remained 0.006833.

The one change among the five additional graphs was on the anonymous,
perturbed T2-hard pathway from `v02` through a hidden state back to
the rate of `v02` (graph `ceb790b24e24404f09`). Lower NMSE is better.

| Local alternatives on that graph | Training | Development validation |
|---|---:|---:|
| Best original law, single proportional stage | 0.049472 | 0.036584 |
| Nonlinear-loss control | 0.049344 | 0.033790 |
| Qwen cubic loss, both prompts | 0.035926 | 0.030127 |
| Deterministic expansion in the earlier comparison | 0.034478 | 0.029938 |

The cubic response reduced this graph's validation error by 17.65%
versus its four-law reference. The earlier deterministic expansion
achieved a similar error by adding a parallel saturating response,
which describes a *different* set of predictions. The frozen graph on
the same panel already achieved 0.003193 with local refitting. This
example demonstrates a new equation that helped a weaker graph. It
provides no evidence for replacing the frozen graph.

## Remove the suggested structure

The [whole-equation experiment](PHASE_C_HYPOTHESIS_EXPANSION_OPEN.md)
asks whether Qwen can take the step from the first class to nonlinear
removal itself. Use the same nine previously impossible claims. Supply
one state, its arguments, $g,\tau>0$ and the arithmetic grammar. Withhold
the form of the balance, nonlinear loss, examples and the power rule.
Ask Qwen to write both $P$ and $H$ in

$$
\tau\dot z=P(x,z,g),\qquad h=H(x,z).
$$

For the structural test the algorithm extracts
$F(x)=P(x,0,1)$, $B(z)=-P(0,z,1)$ and $R(z)=H(0,z)$.
Then it checks $P=gF-B$ and $H=R$ as identities, the domains,
monotonicity and the three predictions. For other equations it tries
to prove the behaviors independently. This permits useful behavior
without a match to the expected structure.

**Three of nine** supplied a qualifying equation from this class. A
fourth supplied $\tau\dot z=x-z^3,\ h=z^2$, which meets the three
predictions but omits the adjustable gain required by the request.
It is retained in the audit, with no gain silently inserted. One
declined and four reached the token cap. All four complete affirmative
proposals used a nonlinear removal term. Only three counted.
By comparison, the supplied balance template led to 5/9 successes and
the template with the necessary power condition to 7/9. Differences in
task difficulty and truncation are part of these counts.

These nine cases come from six of the original public roles. Several names
describe two stages. A one-state balance can realize the three predictions
while saying nothing about the existence of two physical stages. This is
why the tests say “expressible”, even when an equation matches exactly.

For the three qualifying equations we compared each against the original
on the two graphs attached to the same public role. The table shows the
two development validation NMSEs for each law. In each column the
first number is the training winner of the original four, followed by
the new equation. All inputs are anonymous in these six applications.
The same mathematics was also offered in the template trials, sometimes
for a *different* role.

| Qwen model on positive magnitudes | Graph cohort | Canonical | Perturbed |
|---|---|---:|---:|
| $\tau\dot z=gx-z^2,\ h=z^2/(1+z)$ | Frozen, hard | 0.008382 → 0.012471 | 0.003193 → 0.007535 |
| $\tau\dot z=gx-z^2,\ h=z^2$ | Frozen, easy | 0.005092 → 0.005956 | 0.010181 → 0.016841 |
| $\tau\dot z=gx-z^3,\ h=z^2$ | Earlier alternatives, easy | 0.003841 → 0.045472 | 0.008264 → 0.019021 |

All six fits passed the numerical checks. Four duplicated earlier
graph–equation fits and two needed new optimization. Training and
validation NMSE were higher in all six. The same cubic law that
helped a weaker graph did poorly here. A certificate of the chosen
qualitative predictions is very different from an accurate coupled
forecast. In particular, the new outputs can be unbounded even when
Qwen's interpretation uses the word “saturable”.

## Can we derive a sharper distinction from the equations?

The three original predictions admit mechanistically different models.
Consider the deterministic witness and Qwen's cubic equation on positive
deviations. Both start with a flat tangent, rise less than twofold under
doubling and decline immediately at shutoff.

| | Deterministic | Qwen |
|---|---|---|
| Rate $\tau\dot z$ | $g x/(1+x)-z^2$ | $gx-z^3$ |
| Effect | $h=z^2$ | $h=z^2$ |
| Steady effect | $gx/(1+x)$ | $(gx)^{2/3}$ |
| Limit as input increases | $g$ | Unbounded |
| Time to quarter divided by time to half | $1+\sqrt{2}\simeq2.414$ | $3$ |

The last two rows are **post-hoc**. They were not given to Qwen or
used for model selection. The runtime derives them without using variable
names, benchmark labels, fitted coefficients or measured trajectories.

### A measurement independent of the fitted time scale

After a pulse ends and any immediate jump has taken place, take the
remaining isolated contribution $h=R(z)$ with $\tau\dot z=-B(z)$ and
$z>0$. Suppose $B,R$ are the regular, strictly increasing rational maps
above with leading powers $r,q$ at zero. Put $\delta=(r-1)/q$.
If the following ratio is constant, its value $K$ is positive.

$$
\frac{B(z)R'(z)}{R(z)^{1+\delta}}=K.
$$

The exponent is forced by matching leading powers at zero. The runtime
sets $W=B R'/R$ and tests $W'/W=\delta R'/R$ as a polynomial identity
after clearing denominators. This is equivalent on $z>0$. It avoids
evaluating fractional powers of unknown state values. If verified,
$\tau\dot h=-K h^{1+\delta}$. Starting at $h_0>0$, the time to reach
the fraction $f$ of $h_0$ is
$\tau h_0^{-\delta}(f^{-\delta}-1)/(K\delta)$ for $\delta>0$ and
$-\tau\log(f)/K$ when $\delta=0$. Hence

$$
\frac{t_{1/4}}{t_{1/2}}=1+2^\delta.
$$

This holds for every positive starting amplitude. A pure exponential
has ratio 2. If the identity fails, the algorithm gives no universal
ratio. It reports the tail inferred from the leading terms. For $r>1$
the tail scales as $t^{-q/(r-1)}$. With $r=1$ the late decay is
asymptotically exponential. A serial stage that is still rising or a
state that stops changing gets a separate classification.

Here a comparison is a Qwen equation matched to the deterministic
equation for the **same** claim. The original 25 pairs each represented
two explanations. Across all expansion prompts we obtained 25 matched
equation comparisons on 17 claims. In 14 the equations differed in
whether the steady effect had a plateau. Ten of those also had distinct certified
quarter-to-half time ratios. Reuse matters here. The 14 cases represent
four distinct equation comparisons, and the ten timing differences all
come from the example above. There is no claim of 14 independent discoveries.

T2 observes a coupled output, not the isolated contribution under an
ideal pulse and noiseless shutoff. A numerical time ratio computed from
the whole output need not match this identity. These are implications
one could check with such a measurement. They cannot identify the true
mechanism on the available data.

## Is the advantage of asking for competition robust?

The earlier matching rule stays fixed. The table changes the available
equations and reuses the **same 56 new blocks** per condition. An entry
is the number of blocks offering two nonempty, disjoint sets. The first
two rows were planned before generation. The rest are sensitivity checks.

| Available equations | Competing | Two, neutral | Two independent calls |
|---|---:|---:|---:|
| Original four | **5** | 1 | 0 |
| Original plus certified Qwen expressions from the first expansion | 10 | **13** | 11 |
| Previous row plus Qwen nonlinear losses, either prompt | 15 | **21** | 18 |
| Full deterministic menu of 96 | 17 | 14 | **18** |
| Full menu plus two nonlinear-loss witnesses | **27** | **27** | 25 |

For the last row the joint prompts split evenly. Each succeeded alone
on nine blocks, and 38 blocks tied. At least one usable equation was
available on 51, 48 and 52 blocks respectively. Randomly reassigning
partners among the completed competing replies gave an expected 27
pairs, exactly the observed count. The best reassignment could produce
34. A candidate can be useful even if the other one in the same reply
fails. This makes a case for collecting proposals first and matching
them by actual mathematical differences.

The full menu is larger than the deterministic set reused in the
original 25 pairs. There we used one offer per unsupported claim.
Here we asked which of the new replies the entire menu *could* cover.
Both Qwen nonlinear presentations cover the same two new patterns
despite their different direct success counts.

## Does the difference survive fitting?

In a [supplementary replay](PHASE_C_HYPOTHESIS_EXPANSION_FORECAST.md),
each of the 168 fresh pairs could supply at most one equation per slot.
We kept the original law first when possible. Else we chose a compatible
expanded law by the prespecified order. Both libraries include nonlinear
loss. The Qwen library also includes the original four and pools the
certified laws from both decoding modes and both nonlinear-loss prompts.
The deterministic library includes the full menu and both witnesses.
This measures the value of the extra candidate, including the possibility
of retrieving a better **original** equation.

Across all 13 graphs the runtime needed 126 distinct graph–equation fits
outside the original four. Of these 34 were already available and 92
required new fitting. Of 126 fits, 116 passed numerical checks. Eight
failed and two had domain warnings.

### Give the chooser only what the two hypotheses suggest

Each row has 64 applications to the eight frozen graphs. “Rescued”
counts cases without a usable first choice that got one from the second
hypothesis. The last three columns compare the original first choice to
the training winner among both on development validation. They cover
only the cases with a usable first choice.

| Expanded library | Request | First usable | Either usable | Rescued | Lower NMSE | Near tie | Higher NMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Deterministic | Competing | 50 | 62 | 12 | 21 | 29 | 0 |
| Deterministic | Two, neutral | 46 | 58 | 12 | 10 | 36 | 0 |
| Deterministic | Independent | 46 | 58 | 12 | 12 | 34 | 0 |
| Qwen | Competing | 42 | 60 | 18 | 7 | 35 | 0 |
| Qwen | Two, neutral | 46 | 56 | 10 | 7 | 38 | 1 |
| Qwen | Independent | 44 | 58 | 14 | 13 | 30 | 1 |

A direct comparison on the same graph, seed and mode helps separate
candidate availability from forecasting quality. In this exploratory
check “lower” favors asking for competition. The first two columns count
cases where only one prompt provided a usable equation. The rest compare
the common subset after choosing between the two slots by training NMSE.

| Library and comparison | Only competing | Only other | Lower | Near tie | Higher |
|---|---:|---:|---:|---:|---:|
| Deterministic vs neutral | 6 | 2 | 21 | 24 | 11 |
| Deterministic vs independent | 6 | 2 | 20 | 18 | 18 |
| Qwen vs neutral | 8 | 4 | 17 | 23 | 12 |
| Qwen vs independent | 6 | 4 | 15 | 21 | 18 |

The instruction has some descriptive advantage over a neutral joint
request here. Against two independent proposals its advantage is small
or reversed. The strongest result is that a second slot frequently
supplies a usable model.

### Keep the original search available too

On the frozen graphs, no expanded pair gave a practically lower
validation NMSE than keeping the training winner among the original
four. Just one request changed the selection, in the same way in both
libraries. In canonical named T2-easy, direct mode seed 102, Qwen’s
second hypothesis entailed a flat onset, exact doubling and decline
after shutoff. Both libraries mapped this to
$\tau\dot z=gx-z^2$ and $h=z^2$ on positive deviations. Training NMSE
fell from 0.011249 to 0.010820. Validation NMSE rose from 0.009199
to 0.009551, within the practical tie band. The affected output $U$
improved slightly, while $I$ got worse. The original wording called
this a linear delay even though the compatible dynamics are nonlinear.

Across the five earlier, weaker graphs, all gains again came on the
same graph described in the nonlinear-loss study. Pooling compatible
mathematics across roles helped expose useful alternatives. These data
do not support replacing the existing search or treating generated
biological explanations as verified.

## Scope and reproducibility

* The proposal, proof and ranking procedures never branch on the
  benchmark, variable name, units, schedule or a chosen trajectory.
  The experiment uses T2 and a separately constructed sensor check.
  Transfer to arbitrary data, graph structures and scientific language
  remains open.
* We replayed the deterministic checks using anonymous graph and role
  IDs and just the three qualitative predictions, removing the hypothesis
  names and explanations. All 50 initial decisions and all 168 new
  pair classifications were unchanged. Holding numerical evidence fixed,
  the runtime also reproduced all 624 training decisions (13 graphs,
  eight seed and decoding combinations, three prompt conditions and two
  libraries). This tests the algorithm conditional on Qwen’s answers.
  The answers themselves may depend on the scientific wording.
* Forecasts use the existing coupled graph, effective initial
  contribution and input scaling. An impossible initialization is a
  recorded failure. Only the local gain and time multiplier can change.
  Each is bounded between 0.25 and 4 and has a joint budget of 36
  optimizer evaluations. This is a local comparison. A different
  graph, full refit or different initialization could change the result.
* Each graph uses 16 training events for fitting and selection. For a
  numerical tie within $10^{-12}$ an original beats an addition.
  After locking the choice, validation forecasts use the four previously
  examined development events. A practical tie in reporting means an
  absolute NMSE difference within the larger of $10^{-4}$ and 5% of the
  smaller error. Events, paraphrased roles and model seeds are dependent.
  Validation results are descriptive. No test outcomes entered this study.
* Eight frozen graphs include named and anonymous presentations of four
  numerical panels. The other five graphs were constructed in the earlier
  [hybrid study](PHASE_C_LATENT_HYBRID.md). “Original” on any graph means
  the best of the four locally refitted equations by training loss.
  Neither the frozen pipeline nor its official recommendations changed.
* The offline report includes individual hypotheses, compatibility
  checks, fits and interactive trajectory plots for both sets of graphs.
  Model text is treated as data. Only expressions validated by the
  restricted grammar reach numerical simulation.

## Replay the comparison

Run the following blocks in one Bash shell from the checkout with the
original [paired prediction study](PHASE_C_LATENT_PREDICTIONS.md), its
[graph archive](PHASE_C_LATENT_HYBRID.md), the eight new local job
journals and the original environment. Generated outputs and model
answers are excluded from Git. The setup re-creates public batch files
and checks any existing ones. These commands make no model calls.

```bash
set -eo pipefail
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_DYNAMIC=FALSE
cc=scripts.hypothesis_expansion
nxt=output/hypothesis-expansion-20261224
prev=output/latent-predictions-20261224
parent=output/latent-hybrid-20261224
det="$nxt/deterministic"
syn="$nxt/synthesis"
lossstudy=0010131845c863086797c215b018dbe1695d67affc026f49a372f0ad5f822c3f
openpin=24d7a6ab3d207c1e550d828c0a377b9ae281eb2e7c5694bb31f3767c71d6b08e
firstans=fd59f65e7e755c82072e104051df3c07516c62d73b3508457053ce6314f344ab
fitpin=1b5c29882eb7db0d3300e8e43390c555b228f5ab710a802fdcbe6193d57c007e
combopin=ff1e458a3018c885469990f6050d296c11260ea921bc966006d7f2364a81c110
issuedpin=d975b4cb9fb996d6282d07853a9255a6ef20f560e9de204d73afe39a7d6ae622
oldreview=aa2b9404c2cfbfc7109a74dff35d6cd7b4f6063bbf8b2b24bf2ad3554d1605fb
balpin=b5fed5b303fbf9b8f61a93b5577db02319e0e0bc378630088f0156041e9655c0
comparison=fc095779e174155db6e05d57c6b1424e437a2bebc6200f54b072e1da4f0eaac9
fplan=29f75b0ac9d79c3ff5bad7bc008ad8c1ad0c3490b3c97a05e667597bd6d91538
study_stage() {
  local mod="$1"
  shift
  python -m "$cc.$mod" "$@" | tail -1 | grep -E '^[0-9a-f]{64}$'
}
```

Verify both registered request plans and compute the deterministic
control, including every numerical checkpoint used in the comparison.

```bash
test "$(study_stage competition build "$nxt" "$prev" "$firstans")" = "$comparison"
test "$(study_stage families build "$nxt" "$prev" "$firstans")" = "$fplan"
autopin=$(study_stage catalog "$nxt" "$prev" "$fplan")
autofitpin=$(study_stage refit "$det" "$prev" "$parent" "$autopin" "$fitpin" --workers 4)
autodecpin=$(study_stage decide "$det" "$prev" "$autofitpin" "$combopin")
autoisspin=$(study_stage issue "$det" "$prev" "$parent" "$autodecpin" --workers 4)
autoscorepin=$(study_stage score "$det" "$prev" "$autoisspin" "$issuedpin")
autostudy=$(study_stage analysis "$det" "$autoscorepin")
```

Read all cached replies in their registered order. Verify request
identity and check receipts, decoding modes, costs and completion.
Count the comparison on the original library separately from expansion.

```bash
cmpans=$(study_stage competition audit "$nxt" "$prev" "$firstans" --sealed "$comparison")
matchpin=$(study_stage matched "$nxt" "$prev" "$cmpans" "$autoscorepin")
recombinedpin=$(study_stage recombine "$nxt" "$matchpin")
```

Certify the proposed laws, fit with training trajectories and commit
the choices before issuing forecasts. Score development validation
separately. Resolution and retry checks do not modify the choices.
The last command writes the offline interactive report.

```bash
famans=$(study_stage families audit "$nxt" "$prev" "$firstans" --sealed "$fplan")
syncatpin=$(study_stage catalog "$nxt" "$prev" "$fplan" --answers "$famans")
synfitpin=$(study_stage refit "$syn" "$prev" "$parent" "$syncatpin" "$fitpin" --workers 4)
syndecpin=$(study_stage decide "$syn" "$prev" "$synfitpin" "$combopin")
synisspin=$(study_stage issue "$syn" "$prev" "$parent" "$syndecpin" --workers 4)
synscorepin=$(study_stage score "$syn" "$prev" "$synisspin" "$issuedpin")
synsens=$(study_stage sensitivity "$syn" "$prev" "$parent" "$synfitpin" --workers 3)
synrefine=$(study_stage retry "$syn" "$prev" "$parent" "$synfitpin" --workers 2 --debit 2)
test "$(study_stage loss_requests build "$nxt" "$prev" "$autopin")" = "$balpin"
balans=$(study_stage loss_requests audit "$nxt" "$prev" "$autopin" --sealed "$balpin")
balscore=$(study_stage balance_trial "$nxt" "$prev" "$parent" "$autodecpin" "$balpin" "$autoisspin" "$issuedpin" --workers 4 --answers "$balans")
notepin=$(study_stage notation "$nxt" "$famans" "$balans")
synstudy=$(study_stage analysis "$syn" "$synscorepin" --matched "$matchpin")
test "$(study_stage open_requests build "$nxt" "$prev" "$balpin")" = "$openpin"
openans=$(study_stage open_requests audit "$nxt" "$prev" "$balpin" --sealed "$openpin")
opencheck=$(study_stage open_audit "$nxt" "$prev" "$openans")
libscore=$(study_stage library_trial "$nxt" "$prev" "$parent" "$syndecpin" "$matchpin" "$lossstudy" "$synisspin" "$issuedpin" --workers 4)
openscore=$(study_stage open_trial "$nxt" "$prev" "$parent" "$syndecpin" "$opencheck" "$lossstudy" "$synisspin" "$issuedpin" --workers 4)
relabelled=$(study_stage relabel "$nxt" "$syncatpin" "$libscore" "$opencheck")
synrev=$(study_stage publish "$syn" "$prev" "$nxt/review" "$synscorepin" "$oldreview" --comparison "$matchpin" --balance "$balscore" --expanded "$libscore" --open-check "$opencheck" --open-score "$openscore" --anonymous "$relabelled")
```
