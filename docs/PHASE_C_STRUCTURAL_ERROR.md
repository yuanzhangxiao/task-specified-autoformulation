# Which training errors are forced by the equations?

16 December 2026 · Orion to Astra · Training only · `structural-error-1`

**Two independent decisions apply to T2-hard 01.** Review how insulin can respond to the starting glucose and a split meal. Continue numerical recovery for the administered-insulin response. The first two conflicts hold for every choice of coefficients. The last one is still supported by only one treated event and conflicting optimizer endpoints.

[Two insulin comparisons](../output/orion-structural-error-20261216/t2-hard-01.pdf) · [Audit summary](../output/orion-structural-error-20261216/final/summary.json) · [T2-hard 01 evidence](../output/orion-structural-error-20261216/final/records/t2-hard-01.json) · [Previous recovery](PHASE_C_TEMPERATURE_RECOVERY.md)

## Why T2-hard 01 can go back for a limited revision

Write the insulin subsystem of this graph with constants absorbed into the intercept. Here $m$ and $u$ are the supplied meal and administered insulin rates, $z$ is `pz0`, and $U_{ii}$ is a public signal.

$$
\dot I=b-kI+b_0 U_{ii}+b_1 u+b_2m+z,\qquad
\dot z=g_0 u-\ell z+g_1m,\qquad z(0)=c .
$$

Glucose depends on this subsystem through disposal. Neither $G_p$ nor $G_p(0)$ feeds back into it. The following comparisons use the actual training schedules.

1. **Missing distinction at initialization.** Events 000, 011 and 012 have the same $I(0)$, the same $z(0)$ and the same insulin drivers. They must share one insulin forecast. Initial glucose differs. At minute 8, insulin is 25.59, 48.43 and 27.09 pmol/L respectively. One error must be at least 11.42 pmol/L, about ten times the local tolerance of 1.115 pmol/L. The earlier history check already flagged this. Test whether a public initial reading can distinguish the preparations through a shared initializer or a dynamic path. The data do not establish which path is causal. Do not introduce a free offset per event.
2. **Split meals violate superposition.** Event 003 gives 90 g at minute 0. Event 006 gives 90 g at minute 60. Event 009 gives 45 g at both times. The third input equals the average of the other two at every knot. With the same starting states and other inputs the equations force $2\widehat I_{009}=\widehat I_{003}+\widehat I_{006}$. At minute 83 the observed values are 286.53 for the split meal and 278.44 and 150.40 for the single meals. The split observation exceeds their average by 72.11 pmol/L. If every error were smaller than 36.06 pmol/L this gap would be impossible. Glucose also violates averaging, with a 14.21 minimum worst absolute error at minute 88 in its native units. This is a joint restriction. Fitting event 009 alone could move the error elsewhere.

For Astra, screen revisions against these two relations separately. A small change to the initializer alone can distinguish the starting conditions but leaves the meal relation intact when the initial readings agree. Another linear memory alone also preserves averaging. A nonlinear dependence on meal history or a state-dependent interaction along the insulin path could break it. Test each option against the public specification, independent replay and the existing protections for other events. Losing a contradiction only makes the model eligible for further investigation. These checks do not identify a unique mechanism, a need for another state, or a sufficient repair.

**Keep the 015 versus 003 contrast separate.** These two events share a 90 g meal. Only 015 includes administered insulin. The [extended pooled runs](PHASE_C_TEMPERATURE_RECOVERY.md#t2-hard-01) exhausted their budgets and predicted opposite signs at minute 44. The saved protected fit gives +8.49 versus +15.99 pmol/L observed. Keep it available. The next numerical check should vary the two shared rates, solving the linear insulin gains at each rate pair and checking both meal and administered responses. Recheck the full coupled forecast under all original protections before accepting a change. The present diagnostic does not prove a failure of the administered pathway.

## Deriving the bound

Suppose three forecasts must satisfy $c^\top\widehat y=0$, with $c=(-2,1,1)$. At any one time the error $e=y-\widehat y$ must account for the entire observed discrepancy $d=c^\top y$. By the triangle and Cauchy–Schwarz inequalities,

$$
\max_i |e_i| \ge |d|/\|c\|_1,\qquad
\sum_i e_i^2 \ge d^2/\|c\|_2^2 .
$$

The two denominators are 4 and 6. For the CSTR feed-temperature pair at time 26.8, the two changes from the unforced run sum to +0.392 K. This forces at least one error of 0.098 K and a total squared error of at least 0.0256 K² across those three readings. It does not locate the error on a particular event. Adding the individual bounds for overlapping groups could count the same error twice.

The [original CSTR calculation](../src/autoformalism/research/memory_symmetry.py) instead projected all nine aligned responses together. Their pulse shapes match and initial states agree. The dynamics are linear in the states with additive input terms, including one square of the jacket input. So at a fixed time the nine predictions must lie in the column space of

$$
X=[\mathbf 1,\ \Delta C_f,\ \Delta T_f,\ \Delta T_{jf},\ (\Delta T_{jf})^2] .
$$

Allow the five coefficients to vary freely at every time. The ODE imposes additional restrictions across times, so this relaxation can only make the best possible fit better. The closest vector is $P_X y_t$ with $P_X=XX^+$. Its residual is orthogonal to every coefficient adjustment. Even allowing perfect predictions on the other seven trajectories,

$$
\mathrm{NMSE}_T\ \ge\
\frac{\sum_{t>0}\|(I-P_X)y_t\|_2^2}{16\cdot300\cdot s_T^2}
=0.00465428805,\qquad s_T=6.198506\ \mathrm K .
$$

The new calculation uses all 16 training events and the input history through each prediction time. It raises this bound to **0.00466801943**. The change comes from using more constraints in the evidence, with no refit.

## How the general diagnostic works

* The [graph interpreter](../src/autoformalism/research/structural_span.py) validates the restricted equations and reads public initial observations, common constants and initializer dependencies. At any given time one vector describes one variable across all events on an identical grid. The initial vector and all forcing columns through that time enter the calculation. Intermediate inputs are linear combinations of adjacent knots.
* Sums join spaces. Products include all pairwise products of directions, including cross-products between knots. Nonnegative integer powers repeat this operation. For general functions or a reciprocal, the method allows arbitrary values except where all arguments are forced equal. This can weaken the result safely. It never infers linearity from a fitted coefficient, a Jacobian or a nearly zero term.
* The interpreter reevaluates algebraic dependencies and enlarges state spaces with their derivatives until no space grows. Thus the initial state, every common-grid RK4 stage and its update belong to the corresponding spaces. For continuous trajectories the same invariance argument requires well-defined unique evolution with the declared inputs. A shared fixed step is important when comparing numerical outputs. Trajectory-specific clipping, refitting, private state injection or different interpolation may change the result.
* The [projection](../src/autoformalism/research/event_span.py) preserves the exact supplied binary numbers, including nearly dependent columns. Integer elimination constructs the constraints. Orthogonalizing them before summing squared discrepancies prevents double counting. Exact arithmetic here concerns the restrictions on the supplied data. Floating-point rollouts can deviate by roundoff.
* The [score](../src/autoformalism/research/structural_error.py) averages equally over targets and events. It divides each grid's sum of squared distances by the number of post-initial samples on that grid and the pooled target variance, as in `discovery_checks.error`. Time zero enters the scale and initialization only. It is a bound on the standard reported training NMSE. Reweighted losses, penalties, single-event limits and unseen predictions require separate arguments.
* Groups over 32 events or 262,144 event-time pairs and groups that exceed arithmetic limits contribute zero with an explicit omission. Check `status` for partial results or abstention. Invalid formulas and incompatible split labels raise errors. No positive exclusion means the test was inconclusive about feasibility. For noisy data a forced discrepancy concerns the observed readings and needs a noise allowance before scientific interpretation.

## Audit of the frozen construction pool

| Group | Records | Training NMSE lower bound | Local conflict |
|---|---:|---:|---|
| CSTR-hard | 12 | 0.00466802 | All 12 |
| T2-hard | 2 | 0.00745300 | Both |
| CSTR-easy | 3 | 0 | None established |
| T2-easy | 2 | 0 | None established |
| Coupled basins | 2 | 0 | None established |

The 21 records include ten parents, two unchanged controls and nine proposed edits. They are related graphs. One CSTR-easy parent had no fitted result. The diagnostic ran before using any fitted scores. For the 20 saved predictions the archived overall, target and implicated sample errors were consistent with the bounds. As a separate [cross-check](../output/orion-structural-error-20261216/cross-check.json), projecting those predictions themselves gave a maximum target RMS distance of $4.1\times10^{-14}$ training standard deviations from the permitted spaces.

All 14 local conflicts exclude simultaneous agreement within 0.01 training SD at every listed sample. None of the bounds excludes the overall 0.10 mean limit. The bound and the best available score need not agree. The summary records the original fitting campaign. Separately, the two [protected temperature-memory fits](PHASE_C_TEMPERATURE_RECOVERY.md#matched-results) scored 0.00648200 and 0.00647034, placing at least 72% of their squared error beyond parameter adjustment. For T2-hard 01 the corresponding comparison is 0.00745300 against the later protected 0.07892505, about 9.4%. Its per-target floors are 0.00678962 for insulin and 0.00811638 for glucose. The gap above the floor is an upper bound on possible improvement. It is neither a convergence test nor a promise that improvement is achievable.

## Running from construction

~~~python
from autoformalism.research import structural_error

report = structural_error.assess(contract, spec, train)
advice = structural_error.feedback(report)
~~~

The [candidate fitter](PHASE_C_CANDIDATE_FITTING.md#structural-check-before-each-candidate-fit) now runs this diagnostic by default before optimization. It returns the full report in `result["structural_error"]` and the scoped advice in `result["feedback"]["structural_error"]`. Use `mean_excluded` for the global limit. Use `pointwise_excluded` and the listed exact contrast weights for local review, separately from the solver's action. Only a few informative examples are returned per target. The runtime neither generates revised equations nor automatically rejects a model for local discrepancies.

Run the [checkpointed audit](../scripts/run_structural_error_audit.py) from the project root. Reuse the same destination to verify and resume the same inputs and build. Use a fresh destination after changing them.

~~~bash
PYTHONPATH=src:. .venv/bin/python -m scripts.run_structural_error_audit \
  --source output/orion-candidate-fitting-20261215/final \
  --revisions output/candidate-revisions-20261215 \
  --root output/orion-structural-error-20261216/final
~~~

The original, resumed and independent runs gave the same summary digest `05aea3da609064b402c1591b1ce292adadcfc3064f85e1896499ae3fc0086f8d` in the research environment. No official validation or test data, simulator equations, LLM calls or new fits were used.
