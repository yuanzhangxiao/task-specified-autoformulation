# One feedback loop for repeated transients

## What this tests

The additive pulse revision preserves all predicted differences for matched
input schedules. It can cost nearly two copies of the system and inherits
any errors outside the revised path. Test an independent, smaller challenger
that generates the absolute levels with one feedback loop. Keep the locked
public graph panel unchanged. Recover fitted and omitted-event shapes,
incidence of missed secondary inputs, the intervention contrasts and overall
error, with every numerical failure counted. Selection is fixed before scoring
the new forecasts. The library reflects earlier development results, including
a full-training pilot. These public training events are development evidence.

## Inputs and candidate construction

The program receives only the prompt and the fitting rows of a single packet.
It reads roles and exclusions using the existing public reader. Require two
targets, no additional covariates, a common regular grid, one pulse driver
with at least three distinct schedules with matching starts and other forcing,
and up to two other inputs. Exclude a coupled route if any relevant path
would violate a ban. If a baseline loss is declared, bind its stock as the
first coordinate and use the supplied loss baseline. Otherwise try both
directions. Check the graph against the required clauses again after fitting.
Send inapplicable packets through the existing forecast policy unchanged
when comparing the methods.

Use time divided by the fitting horizon, center each level at its median
initial value and scale by its fitting standard deviation oriented to the
typical signed excursion. Call the coordinates \(x,y\). Initialize from the
observed first samples. The pulse drives one to four consecutive first-order
transit states followed by one or two slower states. Delayed and early flux
from the chain enter the first equation. Every hidden coordinate starts at
zero. Let \(L\) denote the scaled baseline loss relative to its initial
reference and \(w\) other centered, scaled inputs.

\[
x'=F-a x+s b z-L+B_x w,\qquad z'=r(y-z),\quad
s=-\operatorname{sign}(\sigma_x\sigma_y).
\]
\[
h'=m(A\ell(x)+B\ell(x)^2-h),\qquad
y'=k\{h+(C+D\ell(x))R(x')-y\}+B_y w.
\]

Substitute the first RHS directly into the second. The smooth saturation
is \(\ell(v)=v/\sqrt{1+(v/c)^2}\). For \(R\), apply the same construction
to \(v[1+\tanh(v/(.001 c_v))]/2\). Caps are four times a fitting scale of
at least one in the scaled coordinates. The simple arm drops \(B,D\).
The second arm retains those interactions. The third also allows the return
level and first coordinate to modulate transport rates, a bounded fraction to
bypass slow transport, and a weighted mixture of the slow fluxes. Exact
formulas are in `scripts/shape_response/cascade.py` and
`scripts/closed_response/dynamics.py`.

With a specified physical loss, \(Z=\bar Y+\sigma_y z\) tracks \(Y\),
\(dZ/dt=(r/T)(Y-Z)\) and the absolute sink is the supplied baseline
plus \(b|\sigma_x/\sigma_y| Z/T\). Add the matching equilibrium constant
to the source. This is an equivalent balance with a lagged, nonnegative
sink for nonnegative \(Y,\bar Y\) and baseline. It does not identify the
true unobserved flux. An optional direct secondary input is separate.

For any bounded continuous input on a finite interval the positive rate
multipliers are bounded, transport flux grows at most linearly in stored
mass, and both saturations are bounded. Thus the smooth state field has
at most linear growth. This gives unique finite solutions on that interval.
The spectral abscissa computed in `audit.py` only checks local stability
at neutral input. Nonnegative domains are checked on the scoring grid,
with no assertion of global positivity.

## Fitting, selection and reporting

1. Estimate constants conditional on the observed fitting histories, using
   nonnegative least squares inside a bounded continuous rate search. Score
   all eight chain orders per binding. Retain the four best and the shortest.
2. Route each varying additional input into either or both equations.
   If it never varies, leave its response unidentified and disclose any
   missing required path. Its first new variation triggers an explicit
   warning. No external gain or held information is inserted.
3. Fit each arm by simulation, using the same three objective stages.
   Use up to 65 evaluations for level, slope and secondary-input errors,
   then 30 adding extrema and valley height and secant errors, then 30
   adding penalties on the timing, height and sign of matched contrasts.
   Preserve all checkpoints including the initial fit. Screen on refined
   trajectories. These are finite numerical budgets, with no global
   optimality claim.
4. Reject sampled domain failures, unstable rest states and detected pathway
   violations, except for a missing pathway attributable solely to an
   unexcited input. Keep numerical predictions flagged in that case.
   Restrict to one empirical standard error of the best mean fitting NMSE
   (a heuristic for comparability). Rank by number of unresolved secondary
   comparisons, peak misses, all unresolved comparisons, total number of
   model states plus fitted coefficients, then NMSE and deterministic ID.
5. Save decisions for every complement before issuing forecasts from inputs
   and starts. Also save the best fitting loss alone, the initial stage with
   shape selection, and separate equation-family choices. Lock curves before
   scoring. The scientific decision remains unresolved throughout this study.

```bash
python -m scripts.closed_response.study --root "$OUT" --workers 4 "$PUBLIC"/*/
```
