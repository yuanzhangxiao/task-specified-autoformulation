# Why the five largest errors did not prompt a function request

[Earlier transfer panel](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) · [Follow-up design](PHASE_C_PROTECTED_FUNCTIONS_PLAN.md) · [Training check](../scripts/protected_functions/diagnosis.py) · [Independent calculation](../scripts/protected_functions/bounds.py)

This is an explanation of the earlier, already scored panel. The five
systems have the largest mean forecast errors under each original
procedure. They account for 60.1% of the original successor’s total
error. Identifiers belong only to that panel. The follow-up uses
different systems with independently assigned identifiers.

## The actual stopping decision

The pipeline had already requested four initial sketches in every
hybrid run. It then used its deterministic graph review and fitted the
accepted equations. The **later** language request was for the shape of
one rate term. The runtime could place it only on signals already
entering that equation. A large forecast error could never trigger a
call because the forecasts had yet to be made.

All 15 fits cleared the numerical stability screen. Every one stopped
at `no_shared_rate_evidence` in [the location search](../scripts/function_revision/screen.py).
That is before the trial fits of new library or language functions. The
screen projected local changes in each rate onto the trajectories and
compared them with changes obtained by adjusting existing coefficients.

* Across 201 rate and argument choices, 131 cleared the in-sample
  threshold for additional improvement beyond the coefficient directions.
* For each choice, the runtime estimated an adjustment on eleven training
  designs and predicted its local effect on the twelfth, rotating the
  omitted design. The nonlinear base fit had seen all twelve designs.
* Even the best projected adjustment in each fit had **higher** average
  error than keeping the fit. The smallest excess was 0.004016 NMSE.
  Removing the one-standard-error check alone could not help.
  The lack of a request says nothing about the quality of a reply the
  model might have given.

| System | Repetitions | Above margin / tried per run | Keep | Coefficients only | Best local function with coefficients |
| --- | --- | ---: | ---: | ---: | ---: |
| s09 | 0, 1, 2 | 8 / 9 | 0.03647 | 0.05312 | 0.05696 |
| s24 | 0, 1, 2 | 21 / 26 | 0.11553 | 0.16246 | 0.16372 |
| s20 | 0, 1, 2 | 4 / 9 | 0.20166 | 0.23954 | 0.24648 |
| s30 | 0, 2 | 11 / 12 | 0.15600 | 0.21246 | 0.21654 |
| s30 | 1 | 4 / 9 | 0.02863 | 0.03236 | 0.03265 |
| s22 | 0, 1, 2 | 2 / 12 | 0.27189 | 0.33887 | 0.33886 |

These are training diagnostics in NMSE units. The local search requires
a gain above the larger of 0.0001 and 5% of the comparison loss, a gain
above one paired standard error, and two design wins clearing the
margin against each comparator. The surface uses polynomials through degree five
on one or two active arguments. A failure can reflect the chosen
basis, local approximation, sample support, fitting, or a structural
omission. It cannot certify that no useful function exists.

## A stronger diagnosis using exact equalities

Consider two clean runs with identical measured starts and common
hidden preparation. For output $y$, keep every declared ancestor of
$y$, including edges with fitted coefficient zero. This subsystem is
closed to all other inputs. If the supplied ancestor inputs have the
same histories through time $t$ and the covariates agree, uniqueness
of this initial value problem forces identical predictions at $t$.
This includes indirect paths and feedback loops.

In s09, two such events have measured endpoints −0.331 and +0.188 at
time 8, a gap of 0.873 training standard deviations. The input that
differs has no route to the measured output. A sigmoid, a polynomial
or a different parameter vector, however well fitted to the signals
already present, still has to predict the same value for both.

Group the training observations for each output and time by those
exact equalities. Allow each group $C$ an arbitrary common prediction.
With weights $w_i$ from the registered average over events, outputs and
post-start samples and training variance $s_y^2$, its minimum contribution is

$$
\frac{\sum_{i\in C} w_i(y_i-\bar y_{w,C})^2}{s_y^2}
=\frac{\sum_{i,j\in C,\ i<j}w_i w_j(y_i-y_j)^2}
{s_y^2\sum_{i\in C} w_i}.
$$

The left form is used during diagnosis. The right form independently
reproduced the result for every fit, using literal histories. Sum over
disjoint cells. The additional checks that change one excluded input
at a time serve to locate a missing influence. Their overlapping bounds
cannot be added together.

| System | Runs | Missing dependency | Minimum training NMSE | Share of training error | Earlier forecast NMSE |
| --- | --- | --- | ---: | ---: | ---: |
| s09 | 3 | B to first output | 0.01497 | 41.1% | 0.20470 |
| s24 | 3 | B to both outputs | 0.05034 | 43.6% | 0.18744 |
| s20 | 3 | B to first output | 0.12126 | 60.1% | 0.17120 |
| s30 | 2 | B to first output | 0.10395 | 66.6% | 0.19747 |
| s30 | 1 | Both inputs present | 0 | 0% | 0.02924 |
| s22 | 3 | A to second output | 0.15448 | 56.8% | 0.11686 |

The bounds sum to 55.5% of the combined training NMSE over these 15
runs. Applying the same equality argument **after release** to the
earlier forecast designs gives a floor of 32.8% of combined forecast
NMSE. These are lower bounds on the loss of a fixed dependency graph,
not a prediction of how much one edit will save. For all 144 earlier
fits together the corresponding complete-library fractions are 43.7%
and 25.5%.

The s30 exception matters. Its second fit has both inputs driving the
same hidden state and a much lower forecast error. Its best local
adjustment still lost against keeping the fit on every training design.
The equality check is inconclusive there. Different initial proposals
changed several things together, so the comparison alone cannot assign
the improvement to the path.

## What follows for a general algorithm

A mandatory-path check can pass even when a scientifically permitted
driver is missing. Inspect the data for a distinguishable effect and
check the specification before proposing an edit. For a missing route,
compare a deterministic edit with an equal number of coefficient
restarts. For a potentially inadequate function on an available route,
let the language model propose a shape and let the numerical procedure
bind the arguments. Preserve the already completed library winner and
compare with spending the same starts on deterministic alternatives.
The experiment tests each intervention separately.

The lower bound assumes a shared deterministic law and preparation,
exact measurements, matched applied inputs, reliable timing and no
other varying event-specific cause. Input interpolation must respect
the common prefix. A noisy or partially observed packet needs a
different uncertainty analysis. A nonzero bound can require access
to another signal. It cannot determine a unique path, state identity
or physical process.
