# What can the measured inputs explain?

A low mean error can coexist with a missed intervention. We can test both
criteria without specifying a function library, choosing priors or fitting
another equation. The result is an information bound on the measured design.
It addresses what the recorded inputs can distinguish, conditional on the
assumptions below.

## Information available to a prediction

Fix a training packet of \(N\) events. For post-initial sample \(i=(j,k)\)
require exact agreement of clocks through \(k\), observed starts, fixed
covariates, and initial values of all supplied signals. The comparison holds
the initial input value fixed even when investigating omission. It never
credits an effect to a driver because different events started differently.
There are three nested settings for one external input \(u\).

1. **Full history** includes the supplied values of every input and authorized
   auxiliary up to and including \(k\).
2. **Current only** drops the intervening history of \(u\) but keeps its
   present value. All other signals keep their full histories.
3. **Omitted** also drops the present value of \(u\).

Two samples are equivalent under a setting if their available information
is identical. Denote its partition by \(\mathcal P\). This requires shared,
deterministic causal initialization and a unique solution given the supplied
signals, with consistent interpolation. A free event-specific unobserved
initial state could invalidate a group. Measurement error in the conditioning
variables and unrecorded forcing require a different analysis.

The restriction is about the whole input-to-output map. A right-hand side
depending only on the current input can still transmit history through the
state. A supplied auxiliary that changes together with the tested input
can mask the importance of the input, even if there is a real causal effect.

## Two exact optima for a relaxed model class

Allow **any** deterministic vector function of the available information.
It must take one value for each group \(g\in\mathcal P\). Write \(Y_{iy}\)
for observed output \(y\), \(s_y>0\) for its training standard deviation,
and \(w_i=1/(N n_j)\) for the weight of the sample when event \(j\) has
\(n_j\) post-initial samples. There are \(d\) targets.

**Proposition.** The least attainable maximum absolute error, in units of
the respective target standard deviations, is

\[
 B_\infty(\mathcal P)
 =\max_{y,g}\frac{\max_{i\in g}Y_{iy}-\min_{i\in g}Y_{iy}}{2s_y}.
\]

The minimum equally target-weighted training NMSE is

\[
 B_2(\mathcal P)=\frac{1}{d}\sum_y s_y^{-2}
 \sum_g\sum_{i\in g}w_i(Y_{iy}-\bar Y_{gy})^2,\qquad
 \bar Y_{gy}=\frac{\sum_{i\in g}w_i Y_{iy}}{\sum_{i\in g}w_i}.
\]

Both bounds are nondecreasing as we remove information.

**Proof.** The triangle inequality on the extreme pair in each group
gives the lower bound on maximum error. Predicting the midpoint of the
extremes in each group and coordinate attains it. For quadratic loss,
expanding around the weighted mean splits the loss into the stated term
plus a nonnegative weighted square of the displacement from the mean.
These optima can require different predictors. A restriction can only merge
groups, which shrinks the set of allowable predictions. The map that
assigns these representative values on the finite design can be extended
arbitrarily elsewhere. This proves attainment for unrestricted maps.

Consequently, the two values are *lower bounds* for every ODE respecting
the restriction. No claim of attainability within the ODE library follows.
If a time-invariant causal ODE cannot realize the group means, its best
fit can be much worse. The expressions are related to the elementary
minimax constant approximation and least-squares projection identities.
The implementation uses them to diagnose input restrictions and cross-check
the [paired procedure](PHASE_C_SPECIFICATION_REVISION.md).

## The tolerance need not be guessed

For an error budget \(r\) shared in standardized units, let \(b\) be the
full-information floor and \(c\) the floor with an input restriction, for
the same criterion. The diagnostic can report the entire interval.

| Allowed error | Valid conclusion |
|---|---|
| \(r<b\) | Even all the supplied signals fail. Review measurement precision, initialization and missing inputs. |
| \(b\le r<c\) | The restriction rules out meeting the budget, even with arbitrary function forms. |
| \(r\ge c\) | The restriction survives this information check. An adequate ODE may or may not exist. |

Use the maximum-error floors for a maximum error budget and the NMSE
floors for an NMSE budget. The calculation permits separate budgets in
original units via the per-target ranges. At exact boundaries use exact
differences of the recorded binary values as in the paired test. A finite
display may round either way. For constant targets retain the range in
raw units and leave aggregate standardized quantities undefined. These
are approximation errors conditional on a known design. They are not
probabilities and do not identify a measurement noise level.

## Computation

The [implementation](../scripts/phase_c_run/frontier.py) assigns an integer
identifier to each unique prefix by using the previous identifier, new
time, and allowed signal samples as a dictionary key. A current-only
signal enters the group key but never the prefix stored for the next
sample. Dictionary collisions are resolved by equality. No future values
or later sampling schedules are used. For \(K\) samples, \(p\) supplied
channels and \(d\) targets this takes expected \(O(K(p+d))\) work for one
restriction after ordering channel keys. The working storage is bounded
by \(O(K(p+d))\) with the training arrays in memory. For \(m\) external
inputs the implementation makes \(1+2m\) passes, retaining the summaries.
An aligned common grid admits an independent check by explicit enumeration
of all pairs. Two coincident prefixes on differently sized grids are
also usable in the prefix calculation. The older pair enumerator skips
events with different grids.

This method conditions on observed starting values. It cannot determine
how a model will behave on a novel future schedule from those starts.
In particular, a zero lower bound reflects the information available at
the sampled histories. A single unique history per event can give zero
even if all proposed equations are wrong.

## Training-only sensitivity study

Across the 28 available variants the study considered 48 external-input
and variant combinations. The implementation used the same procedure
and recorded a separate limit for each target in its original units.
On these aligned grids the group calculation and direct pair comparisons
agreed on all 384 decisions, covering two restrictions, 48 combinations
and four error budgets.

| Maximum error allowed, in training standard deviations | Omission ruled out | Current value alone ruled out |
|---|---:|---:|
| 0 | 0 | 0 |
| 0.01 | 16 | 16 |
| 0.1 | 14 | 12 |
| 0.5 | 12 | 12 |

At zero tolerance eight variants already violate the full-information
test. It would be invalid to single out an input for such a failure.
The largest full-information floor is only \(2.37\times10^{-10}\)
or less. The same 16 combinations are distinguishable throughout
\([10^{-8}, 0.05]\). This follows from the individual thresholds on
this dataset. The interval is descriptive and supplies no physical
noise model. These are 48 design questions without truth labels. They
are distinct from the [controlled study of known prohibitions](PHASE_C_ORION_SPECIFICATION_TRANSFER.md).

On canonical T2-hard, omitting the variation in the administered input
requires at least one error of 7.996 pmol/L in insulin at minute 44.
Even when its current value is available, the corresponding lower bound
is 6.611 pmol/L at minute 45. Yet the respective minimum mean NMSEs
of the relaxed maps are only 0.0000184 and 0.00000762. Aggregate error
can hide a practically important intervention.

In the named hard reactor, removing feed concentration gives a minimum
aggregate NMSE of 0.3497, and the minimum worst temperature error is
11.40 K. With the current value kept, the minimum NMSE drops to 0.0114
while the minimum worst error remains 11.29 K. Both metrics follow from
the same information partitions. Neither result selects a specific
internal reaction mechanism.
