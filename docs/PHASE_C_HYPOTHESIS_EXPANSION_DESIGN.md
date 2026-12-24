# Can a language model supply a missing equation family?

Exploratory extension, 24 December 2026. Register before requesting any
new equations. The original answers and earlier development results are
known. No change to the frozen method or any benchmark. No test split.

## Question and unit

Recover the original, pre-clarification pair requests. Keep both slots
of every complete response. Attempt expansion only for a slot with an
empty set of compatible original equations. Give the same Qwen checkpoint
the original public role, hypothesis, assumption and three categorical
predictions, unchanged. No list of answers, coefficients from fitting,
trajectory, model name, benchmark identity or simulator is supplied.
Ask for one equation family per distinct request in each of two decoding
settings. Use seed 106, the previously registered temperature, schema
enforcement and output cap. Cache repeated public requests once per mode.
Count original slots, distinct prompts and distinct prediction patterns
separately. No repair of predictions. No post-hoc preference between modes.

## What the constructor supplies

Use the same dimensionless, signed pathway contribution in every graph.
Let $x$ be the driver's deviation and $g,\tau>0$. For one stage use

$$
\tau\dot z=a(|x|)[gF(x)-z],\quad h=R(z)+D(x).
$$

For two serial stages, replace the input of the last stage by a state
$w$ that approaches $gF(x)$, both stages at rate $2a(|x|)/\tau$.
Start the isolated tests at zero. The LLM writes the formulas $F,R,D,a$,
and chooses one or two stages. It can decline. The runtime supplies the
graph template, sign convention, units and two free parameters. Allow
bounded compositions of rational functions with integer or decimal
constants, powers and arithmetic, defined on nonnegative magnitudes.
Extend $F,R,D$ by odd symmetry. Require $F,R$ to vanish at zero and have
strictly positive derivative on the positive half-line. $D$ has the same
conditions or is zero. Require $a$ positive for positive inputs and
nonnegative at zero. Forbid singularities, including removable singularities
in submitted subexpressions. Keep a genuine memory path. These restrictions
keep the equations checkable. They omit many possible explanations.

A jump in $D$'s contribution takes precedence over a subsequent slope.
Otherwise the initial slope is positive exactly for one stage with
$R'(0)>0$. After a finite pulse the slope is zero if $a(0)=0$, negative
for one stage and positive for two if $a(0)>0$. The steady effect is
$R(g F(x))+D(x)$ for $x>0$. Require all stated predictions for every
positive step, duration, gain and time constant. Verify monotonicity,
regularity, and doubling by rational arithmetic. Accept sufficient proofs,
retain counterexamples and distinguish inconclusive tests. A failed
certificate alone does not disprove a hypothesis. Only certified matches
count toward primary yields.

Also report the diagnostic agreement at unit step and gain, on a fixed
grid of steps $1/8,1/4,1/2,1,2,4,8$ and gains $1/4,1,4$, and when the
shutoff word is interpreted as the right derivative after a possible
jump. Keep these sensitivities separate. Report how often a formula is
genuinely outside the old family, and whether the LLM supplies anything
beyond a small deterministic control.

## Comparisons and check on new proposals

For one deterministic alternative per unsupported claim, combine one or
two stages, drive $v$, $v^2$ or $v/(1+v)$, readout $v$ or $v^2$, speed
$1$ or $v$, and parallel path $0$, $v$, $v^2$ or $v/(1+v)$. Choose the
simplest certified match by count of non-default maps and extra stages,
breaking ties in the listed enumeration order. This control uses the same
choice of measurement and the same fit allowance per proposed equation.
Generating and checking many templates costs different amounts of work
from one LLM request. Compare coverage separately from fitting.

Pool the certified additions for each generator across the original
questions. Check both members against the **same** expanded set, allowing
any compatible realization. Distinguish direct success on the requested
slot from borrowing a successful equation on another request. In addition
to the original 25 pairs, measure library coverage on the new comparison
requests in [the paired study](PHASE_C_HYPOTHESIS_EXPANSION_PAIRS.md)
without generating further equations from those answers. Those are new
samples from the same roles. Report explicit disagreements, overlaps,
and disjoint compatible sets. More formulas can also introduce ambiguity.

## Numerical study

For each linked graph with an original unsupported claim, fit the
certified new family submitted for that claim. Deduplicate identical
equations within graph and reuse the original four fits as comparators.
Report each generator and the union. Preserve every earlier effective
start, all other equations and the normalized units. Set the new state
to $R^{-1}(h_0-D(x_0))$ and any preceding state to the same value.
If that is impossible, record a failed transfer. Signal-dependent speed
may leave the state stationary with no input. A parallel path may introduce
a direct dependence. Record such changes explicitly.

Keep the same training optimizer, log gain, log time multiplier, bounds,
36-evaluation cap, simulation refinement, checks and equal event/target
weighting as the original study. Report missing results and numerical
failures. Compare the best original training choice against retaining it
or adding the proposed alternatives. Resolve numerical ties in favor of
the original option. Freeze the choice and issue forecasts before
scoring development validation. Report original and additional graphs
separately. For the original proposals compare distinguishability in
fitted graphs via the earlier measurement procedure using compatible
sets **available on that graph**, including all the original alternatives
and the new candidates offered there. A supported pair needs nonempty
disjoint sets and a common direction of separation beyond numerical
uncertainty. Report whether neither, both, or exactly one set matches
at 0.05 training standard deviations. No claim of biological
identification from these numerical tests.
