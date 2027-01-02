# A nonnegative repair, a forecast tradeoff and a fixed-equation check

2 January 2027. These two experiments extend the [joint fitting comparison](PHASE_C_JOINT_ADMISSION_RESULTS.md). The portfolio test was fixed before any of the new command batches were released. The fixed-equation check was motivated by the first two results and registered before a further blind command design. Each has a separate baseline and forecast archive. The systems and earlier development results were familiar. Orion and Astra are AI agents. There was no external expert adjudication.

**Recommendation.** Keep the constrained graph search and the narrow analytical correction as development options. Preserve an equation that fits well when another search cannot clear the same checks. Evaluate both the absolute trajectories and their differences. The evidence does not justify replacing the frozen pipeline or making either objective universal.

## 1. Combining feasible models and repairing a terminal output

[Design](PHASE_C_BOUNDARY_PORTFOLIO_PLAN.md) · [Implementation](PHASE_C_BOUNDARY_PORTFOLIO_METHOD.md)

We reused the prior four-policy fit archive. No additional coefficients were optimized in this comparison. `pool` could choose only previously approved services. It ranked them by public support, complexity within a narrow score tie, and whole-group prediction error. It chose the same services as the levels objective in all 176 assignments, including the three repeated s34 fits and the one s04 replacement. This supplies no evidence for a benefit of pooling over levels alone. Pooling inherits the cost of both searches.

### Why a constant can solve some violations

The optional `terminal` policy considered one correction only when an invited primary still lacked a proof and pool had no replacement. Require an output that feeds no other state, with scalar decay and a quadratic source in other signals. If the quadratic has a finite negative minimum, adding its exact deficit makes the derivative inward or tangent when the output is zero. Require the public structure to permit a baseline. Verify all signs and finite-horizon existence, the bound on the largest possible shift, all retained training successes, active paths and backup order. Keep the earlier service if anything remains unresolved.

Only s37 qualified, in all three repetitions. Its second measured output has normalized dynamics

\[
y_2'=0.04456654 y_1^2-0.15288080 y_1z_2+0.23133177 z_2^2
        -0.00206309 y_1-0.17918372 y_2.
\]

These coefficients are rounded for display. Exact elimination on the stored coefficients gives a constant deficit of about \(5.51113\times 10^{-5}\). Adding that term to the rate gives the common shift at normalized elapsed time \(t\),

\[
h(t)=\frac{\delta}{k}(1-e^{-kt}),\qquad k=0.17918372\ldots
\]

For the same start and forcing the other states are unchanged. Subtracting two such solutions at equal elapsed time cancels the correction, even for different forcing. It adds a thirteenth process to a twelve-process library, one stored number determined by the other coefficients and zero free parameters. It has no independently established physical interpretation. This is a separate analytical adjustment after selection. No new withheld-group estimates were obtained for it.

| s37 | Earlier | Corrected |
|---|---:|---:|
| Mean training NMSE | 0.00449332 | 0.00446697 |
| Worst event training NMSE | 0.01133092 | 0.01138314 |
| Training features captured | 51/52 | 51/52 |
| Prior constant inputs requiring a substitute | 5/5 | 0/5 |
| Smallest raw value on these examples | −0.00002953 | 0.00024480 |
| Mean NMSE on four new commands | 0.01205255 | 0.01195599 |

All four new commands improved slightly. None of the reductions exceeded both 0.0001 and 5%. The exact all-time bound is 0.00214025 training SD rounded upward. Across the twelve deliveries including repetitions, departure from the analytical shift was below \(2.6\times 10^{-13}\) SD. The largest change to a paired difference was below \(4\times 10^{-15}\) SD. These claims require both primaries to serve. The bound is on displacement, and future error can increase.

The original s34 boundary has negative curvature, so no finite constant solves that unrestricted quadratic. The constrained levels fit changed the rate law instead. Together the two routes removed all 15 distinct s34 and five s37 constant-input failures. These were deliberately adverse numerical checks from earlier work. There are no observations of the true output on those 20 inputs. Successful replay means the primary remained in domain without substitution. Accuracy there is unknown.

### Independent duration and timing changes

The prospective supplement used four new commands per system with one axis changing timing and the other changing duration. The input generation held the public starting conditions, sampling conventions and training input ranges. There were 320 distinct system–commands and 704 deliveries per policy. The post-start NMSE definition and protections are those of the original registered study.

| Panel | Guarded | Joint | Levels and pool | Terminal |
|---|---:|---:|---:|---:|
| 48 systems | 0.08865276 | 0.08865276 | 0.08885720 | 0.08885519 |
| 24 systems | 0.01426897 | 0.01426897 | 0.01426897 | 0.01426897 |
| Eight systems | 0.04822456 | 0.02538103 | 0.02538615 | 0.02538615 |

The **adverse result on s34** is the main qualification to the earlier success. The constrained replacement raised four-command mean NMSE from 0.010200 to 0.020013. Three commands worsened materially and one improved materially. All four used the primary model on each side. The change preceded the s37 correction. On transfer s04, terminal lowered mean NMSE from 0.183085 to 0.000377, improving all four commands. Joint scored 0.000336. All other systems except s37 were unchanged. The repeated assignments represent a single system each.

**Why could the responses improve while total forecast error doubled?** Let \(e_i(t)\) be the error for command \(i\) on a target, divided by the training standard deviation. With a bar denoting the mean across commands at each sampled time, the following identity holds before and after averaging over time and targets.

\[
\overline{e_i^2}=\bar e^2+\overline{(e_i-\bar e)^2}.
\]

The shared error cancels when taking differences. A model can therefore get both input effects closer while missing the absolute level on several trajectories.

| s34 component | Earlier | Constrained |
|---|---:|---:|
| Squared error of average trajectory | 0.002569 | 0.016197 |
| Remaining error after subtracting that trajectory | 0.007631 | 0.003816 |
| Total NMSE | 0.010200 | 0.020013 |
| Matched response error on first axis | 0.016348 | 0.004383 |
| Matched response error on second axis | 0.014287 | 0.011117 |

The last two rows are separate diagnostics. They share an interaction component and are not additive. All five arms made 21 equation substitutions apiece on the 48-system panel. None occurred on the other two panels. Across the five arms and repetitions, 60 of 3,520 matched pair records differed before the inputs diverged. These were four distinct contrasts on two systems where the two commands selected different equations. A service that evaluates the complete proposed command can do this without seeing any future observed output. Keep those predictions in the forecast results and do not interpret them as a single mechanism's response.

## 2. Starting from exactly the same accepted equation

[Exploratory protocol](PHASE_C_BOUNDARY_PORTFOLIO_CONTINUATION.md) · [Coefficient mapping and checks](../scripts/boundary_portfolio/continuation.py)

The primary comparison found cases where conventional fitting achieved a better joint objective than the joint solver itself. The remaining question was whether the joint objective became useful near a good feasible point. We retained the terminal service as `prior`. We started a conventional refinement (`resume`) and a joint refinement (`coupled`) separately from that service's own coefficients. Only an admitted, unamended promotion from the original search could continue.

On 172 assignments nothing qualified. There were only **two independent eligible systems**. On s34 and transfer s04 both starts reconstructed the deployed coefficients to within \(2.8\times 10^{-17}\) in normalized units. The bounded solver then nudged a boundary coordinate into the interior by about \(1.54\times 10^{-8}\) on its relative-or-absolute scale, identically for the two runs. Each used all 108 evaluations. Eight logical starts and 16 endpoint checks represent four distinct starts and 432 distinct optimizer evaluations. Reaching the cap is not evidence of convergence.

The held-back commands used a first pulse and a differently timed second pulse on one input, and a changed time of maximal excursion on the other. We used the same three panel rosters and one independent four-command crossing. No command was revealed until decisions and order reversal were locked. Predictions were fixed before the outcomes. All 2,112 deliveries used the primary equations.

### Training, checked on the admission grid

The common merit is level NMSE plus one quarter of paired response error and one quarter of shape error. Both procedures must improve this quantity, preserve the shape score, and pass all inherited safeguards. Training columns for a declined endpoint refer to that endpoint. Forecast columns below always refer to the actual issued service.

| System and point | NMSE | Shape error | Merit | Worst event | Decision |
|---|---:|---:|---:|---:|---|
| s34 prior | 0.00239867 | 0.00095506 | 0.00345046 | 0.01494589 | Baseline |
| s34 resume | 0.00239585 | 0.00095405 | 0.00344722 | 0.01493527 | Accepted |
| s34 coupled | 0.00241722 | 0.00080145 | 0.00342239 | 0.01495198 | Accepted |
| s04 prior | 0.00023790 | 0.00045220 | 0.00047290 | 0.00060452 | Baseline |
| s04 resume | 0.00023227 | 0.00043750 | 0.00046044 | 0.00058264 | Accepted |
| s04 coupled, better merit | 0.00023898 | 0.00036974 | 0.00044987 | 0.00080117 | Declined |

On s04, the worst-event limit was 0.00070452. Both coupled endpoints exceeded it. The resulting policy comparison measures protection by declining a fit. There is no forecast evidence for either rejected vector.

### All prospective forecasts

| Panel or eligible system | Prior | Resume | Coupled |
|---|---:|---:|---:|
| 48 systems | 0.14680849 | 0.14680849 | 0.14681073 |
| 24 systems | 0.01221255 | 0.01221255 | 0.01221255 |
| Eight systems | 0.01915422 | 0.01915450 | 0.01915422 |
| s34 | 0.001407671 | 0.00140764 | 0.001515186 |
| Transfer s04 | 0.000178465 | 0.000180697 | 0.000178465 |

On s34, coupled lowered training shape error by 16.1%. Mean absolute error in the magnitude of the four paired maxima fell from 0.01661 to 0.01471 training SD, an 11.4% reduction. Every paired peak magnitude improved, while each individual trajectory’s peak magnitude worsened. For the latter the mean error rose from 0.00906 to 0.01005 training SD. All four paired peak signs and times were already correct. All four event NMSEs increased, two materially. The mean increased by 7.64%. About 92.5% of the increase was in the error of the mean trajectory. One axis's paired error increased and the other's decreased. Resume had two small gains and two small losses. Its change in mean NMSE was about \(-3\times 10^{-8}\).

On s04, resume worsened three commands and improved one. All changes were below the material threshold. Peak signs and timing were unchanged, including two one-sample timing errors. Results are conditional on the earlier architecture, coefficients and selection procedure. These tests do not rank optimizers generally or establish a reliable future difference. There were no new language proposals, changes to public specifications or additional search after this control.

## Independent checks and reproducibility

Astra independently audited the training and issued records and computed the reference trajectories. Orion recomputed all scores, checked earlier histories under common inputs and replayed each invited delivery from its issued equation with DOP853. Both studies reproduced in reverse order.

| Record | Independent portfolio | Fixed-equation continuation |
|---|---|---|
| Implementation | `34ed80b9` | `58d6bf9d` |
| Forecast deliveries | 3,520 | 2,112 |
| Scalar comparisons | 210,912 | 126,906 |
| Largest absolute scoring difference | 4.45e−16 | 2.23e−16 |
| Invited deliveries independently integrated | 140 | 48 |
| Largest replay deviation in training SD | 1.79e−8 | 3.60e−9 |

The table rounds numerical upper bounds upward. The full study also retains any unchanged uncertified services. The two repaired systems are evidence for the mathematical check under its stated assumptions. The search does not yet guarantee that every problem will receive a certified equation. For portfolio, run `python -m scripts.boundary_portfolio.single` with `fit`, `fit --verify` and `predict`. It calls the inherited stages and reports the primary's certificate, fallback chain, whether a change occurred and the separate formal support flag. Recovery of the physical process remains unestablished. The continuation is a registered panel control only. It does not add an automatic new polishing stage to the default command.

Local commands and assessment tables are in `output/orion-joint-supplement-20270102/` and `output/orion-joint-continuation-20270102/`. Run `python -m scripts.boundary_portfolio.recheck --help` for the post-release audit. The packages and tests are tracked. The generated synthetic archives are local.

| Record | Portfolio SHA-256 | Continuation SHA-256 |
|---|---|---|
| Training release, raw | `0881f66f8d02208a9f9684bd5e50028025b8936fe91aad352bdc60636c17c5d9` | `6b201ff4e23b0d976e46ea8da780f962cdc88e647c3ba6bef405a70654e8b6c0` |
| Schedules release, raw | `96f5e4105e3abdca1eb9cdfe7de252f90d73e8fee2ebe87516356b3e4389c820` | `07d9464a5f88711c51d1de91e08ddf2a6665abedcc93edeb9baaea2e841b7e80` |
| Forecast submission, raw | `e840f3fb4a5b37e5a916ba60681c166d88f2354f58851d8580a6eec01641bf91` | `a5bc34a468527347dd3ec4e8d3b5bdb65aa84295319fcbe52dce1c4c5291e959` |
| Score release, raw | `52a6d64b2401963b89e9206f51600ca8011d2a3a788e47e2692ca338d3ebf4f0` | `2cfc07decfcd4a62eeda2b3c8be1f142ee64ce674ca90c8c7d5e4817ae9982d3` |
| Independent reconstruction, embedded | `29d5642f1d0f10612cbf553b10d9c9192e5df8df7de5cd8e452dfd820c9725ac` | `f2b5cf9167ec6d931a0453c3ef6d4c3c69b3cd14af95ef94cf71239ab819d032` |
| Service-history check, embedded | `a01464a1d893fde817923f61efd02a201c9b8d7f3166c9ea8e1666a1a3cbc0a3` | same reconstruction |
