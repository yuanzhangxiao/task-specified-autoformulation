# Can a search miss a useful combination of proposed terms?

An exploratory follow-up to the [schedule comparison](PHASE_C_FAMILY_REPLICATION.md).
The motivating observation was that the three-visit search chose models
with the same scores for wide and wide plus 20B on all 48 simulated
draws. A useful combination could still have been missed. This diagnostic
keeps the earlier choices, reports and forecasts intact.

## Design before fitting

Use the same four anonymous sets of proposals and the same 12 sets of
ten training schedules per system. Keep all seven menus from the
schedule comparison. In this diagnostic, restrict new terms to functions
of supplied inputs. Keep the existing decay rate fixed and refit the
constant, the linear input gains and every selected gain jointly. This
restriction permits an exhaustive calculation. It excludes new feedback
from the output, which the previous experiment allowed. Use the same
training normalization, eight integration substeps per interval and
known initial value in every arm.

For each menu and each training set, compare two searches.

1. At each step choose the single addition giving the greatest decrease
   after refitting all gains. Keep earlier terms.
2. Search every subset of up to three terms. Also record the optimum
   for limits of one and two. Use the smaller model in ties within
   \(10^{-12}\) training NMSE and a fixed ordering for remaining ties.

Seal all choices before generating any new schedules for this comparison.
For each training seed \(s\), use 24 independent simulated schedules with
seed \(s+10000\), shared across the systems. Use the original rollout code
to score the selected models. Record equal-draw means and counts of lower,
tied and higher errors at the original comparison tolerance \(10^{-10}\).
Focus on the two nonlinear mechanisms. Keep the linear and product controls.
Do not alter benchmark decisions or issue new model requests.

The benefit of exhaustive over greedy search **within one menu** measures
the cost of irrevocable choices in this restricted problem. Comparing wide
plus 20B to wide **under exhaustive search** measures the additional
training fit available in the proposals at the stated size cap. The
independent schedules tell us whether that fit predicts better on new
inputs. Neither comparison establishes what a globally optimized feedback
model would achieve. The older experiment also imposed additional checks
on accepting a revision. A direct comparison with its error would combine
several changes.

<!-- results -->

## What can be optimized exactly?

Consider a scalar response with prescribed signals \(u\), a known
initial observation and a fixed decay rate. Write its equation as

\[
 \dot y=-\lambda y + a + b^\top u
                   + \sum_{j\in S} c_j h_j(u).
\]

Each \(h_j\) is one family with its inputs and scale already assigned.
The terms can be nonlinear. In the continuous solution their contributions
are convolutions with \(\exp(-\lambda t)\). In the numerical solution
the same linearity follows by induction over the four stages of RK4.
Subtract the free decay of the measured initial value from each observed
trajectory to get a stacked vector \(r\). Stack the intercept and raw
input responses into \(A\) and the candidate responses into \(B\).
Every post-start row of a schedule with \(n_i\) such rows is divided by
\(\sigma\sqrt{Nn_i}\), using the training scale \(\sigma\) and \(N\)
schedules. The squared residual norm then equals the mean event NMSE.

Let \(P\) project onto the orthogonal complement of the columns of
\(A\). The smallest training loss with additions \(S\) is

\[
 L(S)=\left\|Pr-\Pi_{PB_S}Pr\right\|^2,
\]

where \(\Pi_D\) projects onto the column space of \(D\). To see this,
first fix \(c\) and minimize over \(a,b\). That leaves the residual
\(P(r-B_S c)\). Minimizing over \(c\) gives the displayed expression
even for redundant terms. The algorithm evaluates this expression for
every permitted subset. Thus in exact arithmetic its final training
loss is within the declared tie tolerance of the global minimum under
the three-term cap. The result requires unconstrained gains and no added
feedback dependence on \(y\). It gives no guarantee on unseen inputs.

A QR reduction of the stacked matrix preserves every residual norm.
For \(n\) observations, \(p\) candidate columns, \(q\) mandatory columns,
and \(d=p+q+1\le n\), the reduction costs \(O(nd^2)\). Each subset of
size \(k\) costs \(O(dk^2)\) using a thin singular value decomposition.
There are at most \(\sum_{k=0}^3 {p\choose k}\) subsets per menu.
Shared subsets are scored once per training draw. The implementation
normalizes columns, treats projected singular values at or below
\(10^{-12}\) as zero, and independently refits and replays each distinct
final choice. This is a numerical check. It cannot certify rank
decisions for arbitrarily ill-conditioned data.

## Results

We scored 2,262,408 sets of terms across 48 training draws. This count
includes repeated draws of the same menu and distinct formulas that can
represent the same function. There were no new model requests. Using
the wide menu alone gives 49 bound expressions and 19,650 possible sets
per draw. All choices were saved before simulating 24 new schedules per
draw. The number of training draws is 12 per system. Fresh schedules
within a draw share the fitted equation.

Each entry gives mean NMSE for a model with at most three additions.

| System | Menu | Greedy train | Exhaustive train | Greedy fresh | Exhaustive fresh |
|---|---|---:|---:|---:|---:|
| Attenuation | Starter | 0.042792 | 0.042792 | 0.063208 | 0.063208 |
| | Three fixed | 0.040338 | 0.039356 | 0.064338 | 0.069736 |
| | Same arity | 0.040168 | 0.038149 | 0.064304 | 0.073928 |
| | Starter + 20B | 0.039473 | 0.037943 | 0.066289 | 0.066364 |
| | Wide | 1.820e-5 | 1.694e-5 | 3.551e-5 | 3.042e-5 |
| | Wide + 20B | 1.805e-5 | 1.694e-5 | 3.578e-5 | 3.042e-5 |
| Oscillation | Starter | 0.085951 | 0.085951 | 0.121811 | 0.121811 |
| | Three fixed | 0.081604 | 0.079974 | 0.126473 | 0.136511 |
| | Same arity | 0.080361 | 0.077881 | 0.129959 | 0.138367 |
| | Starter + 20B | 0.016191 | 0.016168 | 0.026992 | 0.026915 |
| | Wide | 0.003397 | 0.003278 | 0.007116 | 0.007068 |
| | Wide + 20B | 0.003397 | 0.003278 | 0.007116 | 0.007068 |

The known-form fits, including the correct withheld nonlinearities,
had mean fresh NMSE below \(2\times10^{-17}\) for both nonlinear systems.
The linear and product controls had mean fresh NMSE below \(10^{-18}\)
in every arm. The relevant comparison is between menus with the same
information, at the same cap.

* **Search order.** In the wide menu, exhaustive search reduced training
  error in ten attenuation draws and six oscillation draws. On fresh
  schedules the counts of lower, tied and higher errors were 10/2/0 and
  2/6/4 respectively. Mean fresh error decreased by 14.3% and 0.7%.
  Better training fit did not reliably predict improvement in oscillation.
* **The supplied menu.** The wide search with one new term already beat
  the exhaustive starter plus 20B with three on mean training error in
  both systems. Under exhaustive search, adding 20B to wide changed no
  training optimum at any of the three caps and no final fresh score.
  This rules out a missed improvement from combinations of up to three
  of these terms within the restricted response model, to numerical
  precision.
* **What 20B contributed.** Relative to three fixed additions under
  exhaustive search, the proposed forms won 12/12 fresh comparisons on
  oscillation and 6/12 on attenuation. In oscillation the suggestions
  \(X^2,XY^2,\sin(X)\) can all be represented in wide by using the
  same variable twice, exchanging arguments or using the sine directly.
  In attenuation, the proposals increased the number of bound expressions
  from 49 to 63 without lowering the wide optimum. This leaves one
  particularly informative trial of expansion beyond the wide menu.

## Reproduction

After the schedule comparison, run the commands below with the same
directories. The fit receipt begins with `8240ad366a32f624` and the
score receipt with `08cc028bb827a5f2`. Each run validates the existing
receipts before resuming. The [projection routines](../scripts/curve_families/subsets.py)
accept arbitrary finite sampled inputs. The [driver](../scripts/curve_families/subset_trial.py)
uses the four simulations and the cached replies.

~~~bash
for stage in fit score; do
  python -m scripts.curve_families.subset_trial "$stage" --source "$FAMILY/blind" --original "$A/replicate" --root "$A/subsets" --workers 2
done
python -m scripts.curve_families.subset_figure --source "$FAMILY/blind" --original "$A/replicate" --root "$A/subsets"
~~~

The figure at `$A/subsets/new-schedules.png` shows the first new schedule
for the first fit of each nonlinear problem and all 12 average forecast
errors. The plotting routine independently reproduces the first fit's
full 24-schedule score with the post-start target values masked.
