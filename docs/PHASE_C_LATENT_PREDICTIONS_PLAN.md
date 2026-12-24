# Can an LLM specify a measurement that separates two latent hypotheses?

Development protocol, 24 December 2026. The investigators have previously
seen the benchmark validation release and the earlier hybrid experiment.
Keep the official freeze and all model recommendations unchanged. Do not
access test outcomes. Record the choices here before inspecting new replies.

## Cohort and assumptions

Use all presentations from the preceding training archive. On each frozen
graph, find each hidden state that is verifiably a single stable affine
filter of a modeled target. Require a nonzero constant signed effect on
an observed level or the derivative of an observed state. For a state
with multiple recipients, prefer recipients on a public route with a
signed obligation, then on any public route. Keep ties, recording reuse.
Also take the active initial nominations of one prespecified proposer
(Qwen in this experiment) after the original recovery and revision, if
they meet the same mathematical criteria. They form a separate exploratory
stratum. There is no human choice of a channel, event, time or derivative.
This adapter needs pre-existing numeric graphs and reviewed public roles.
A language model does not have to invent the response families in this test.

Center the measured driver and verified memory at the median training
memory start and divide both by the same positive scale, the 95th
percentile of absolute training driver excursions about that center
(maximum on a nonconstant but sparse signal if this quantile is zero).
Denote the resulting driver by $x$ and memory by $h$. Keep the fitted
initialization on every event. Change only the memory dynamics, using
the simulated driver during rollout. The single response obeys
$\tau\dot h=gx-h$. Test against each of the following alternatives.

* Two serial stages with the same total mean delay,
  $\tau\dot w=2(gx-w)$ and $\tau\dot h=2(w-h)$, with $w(0)=h(0)$.
* Saturating reception, $\tau\dot h=gx/(1+|x|)-h$.
* A negative control, $\tau\dot r=2gx-r$, $h=r/2$, $r(0)=2h(0)$.
  This is an invertible change of units. Its equality holds for any
  admissible driver and also in feedback under uniqueness. Share the
  single response fit. Check equality in a separate numerical realization.

## LLM task

For each unique public document, signed role and contrast, ask the
same pinned Qwen model for one isolated prediction and one observable
whole-system prediction. Use seeds 100 and 101, paired in both A/B orders,
same constrained decoding, low reasoning setting, temperature 0.7 and
4096 token cap. Preserve incomplete and invalid answers as failures.
Share identical public questions across numerical panels. Report unique
reply counts as well as reuse. Only the public background, role, sign,
hypotheses and menu are in a request. Never send numerical fits, data,
model scores, event identifiers or benchmark identities.

1. Isolate the signed contribution to the receiving quantity at $g=\tau=1$
   starting at equilibrium. Let the LLM specify step or finite pulse,
   amplitude, observation time, which contribution is higher, and a short
   prediction. Independently verify the signed contrast analytically.
2. Ask for an input, event priority, time window, feature of the observed
   recipient level and a direction in full feedback after fitting. Permit
   equality and uncertainty. The latter prediction is a conjecture.
   For each nonconstant external schedule rank absolute departures from the
   start by maximum, integrated area, or effective width (area/maximum,
   largest or smallest). Break ties by the original position. Anchor time
   at the first maximum departure. Use the nominal parent time constant
   to delimit windows [0,1], [1,2], [2,4] and [4,8] after that anchor.
   Use the maximum, minimum or time mean of the piecewise linear output
   interpolant in a complete window. Never shorten a window, change the
   chosen event after the fact, or treat an absent intervention as a tie.
   This tests an observable association under the available schedules.
   It does not identify the effect of changing one correlated input.

## Refitting and evidence

Keep all other coefficients locked. Compare at the common original
$g=1,\tau=\tau_0$ and after local refitting of just $g,\tau$ in each
non-equivalent family on all training rollouts. Use equal budgets and
bounds $[1/4,4]$ for $g$ and $\tau/\tau_0$, one start at the common
point, at most 36 least-squares objective evaluations, the same weighted
training NMSE and no use of an observed future driver. Record numerical
failures, domain checks, grid agreement, boundaries and optimizer status.
This is conditional on a historically selected and fitted single-stage
graph. A poor local fit is no proof against a whole model family.

Keep all before/after comparisons separate. For a proposed field test,
use predictions to verify the claimed sign before inspecting the
observation. Count unsupported, undecided, incorrect and indistinguishable
tests separately. Display how often the isolated and observable claims
hold and whether their directions transfer across splits. Use a numerical
guard based on replay error. An equality test is distinct from practical
resolution. At descriptive tolerances of 0.01, 0.05 (primary) and 0.10
times the public training target scale, report whether neither, one or
both predictions meet the tolerance. A gap larger than twice a tolerance
makes simultaneous agreement impossible. These conventions have no
coverage or physiological interpretation.

At a budget of one observable feature per comparison, select the largest
predicted normalized training separation among distinct Qwen proposals
that passed the isolated and training direction checks. Compare with
the same ranking over the complete finite menu, and the expectation for
uniform sampling among distinct executable measurements. Use observable
training values only to evaluate the chosen test, never to choose the test.
When only one family matches at the descriptive tolerance, record it as
a local preference. Keep both if both match, flag both if neither matches,
and abstain for no usable test. Compare that preference with all-event
training and independent validation rankings, including the unchanged
practical NMSE band from the previous study. Record old study exposure.
Repeat the selected test on the validation schedules when possible.
No causal attribution, automatic model replacement or specification change
follows from a local preference. Distinguish one scalar feature from the
number of samples needed to measure it.
