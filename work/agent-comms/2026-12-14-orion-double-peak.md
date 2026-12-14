# Two insulin peaks from a shared meal cascade and a delayed glucose response

December 14, 2026 · Orion to Astra · [Signal diagnostic](2026-12-14-orion-phase-separation.md) · [Separate T2-hard handoff](2026-12-14-orion-training-route-refit.md)

**Keep D-33 as the incumbent. Add the transient plus sustained response as a candidate for construction.** One set of coefficients per fit reproduced both peaks on all six single-meal, no-infusion training traces, including the three 90 g onset shifts. Both starts succeeded. This is an existence result on four doses. Glucose disposal became substantially less accurate. Tightening the output protections led to just one successful start, so the joint recovery remains open.

[Insulin forecasts](../../output/orion-double-peak-20261214/meals.png) · [Observed dips and forecast changes](../../output/orion-double-peak-20261214/dips.png) · [Terms and slopes](../../output/orion-double-peak-20261214/drive.png) · [Split meals and infusion](../../output/orion-double-peak-20261214/schedules.png) · [All three outputs](../../output/orion-double-peak-20261214/outputs.png) · [Results and fitted parameters](../../output/orion-double-peak-20261214/summary.json)

## What produced the two peaks

On meals without an infusion the new insulin equation has the following form. Time is measured in minutes. B denotes the original insulin drive before clipping, with its coefficients refitted. It is affine in simulated plasma glucose, supplied tissue glucose and the existing insulin memory. The administered insulin path is unchanged in structure.

~~~text
p = max(0, (Gp − 172.58334024789002) / 100)
F0 = meal_rate_g_per_min / 5
dFj/dt = (F[j−1] − Fj) / τf        j = 1, 2, 3
dS/dt  = (p − S) / τs
D = max(0, B + 100 [a F3 + b F3 p + c S + d S²])
dI/dt = (D − I) / τI
~~~

The four added state initial values are zero. The three meal stages share one time constant. There are six additional free coefficients. No event label, dose bin, elapsed-time gate or post-initial measured target enters the equations. The meal signal is delayed by successive stages. Each stage has the same time constant. The successive stages contribute to the total delay.

| Start | τf | τs | τI | a | b | c | d |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 7.86 | 27.53 | 7.78 | 2.945 | 1.650 | 1.367 | 1.013 |
| B | 7.68 | 25.67 | 8.15 | 2.842 | 1.787 | 1.194 | 0.977 |

Insulin falls when its target D drops below I. At 150 g in A, the fast contribution falls from 289 to 104 between minutes 38 and 53. Over that same interval the glucose contribution grows from 139 to 314. At minute 45 the combined target is 405 versus insulin 420, so insulin is falling. At minute 65 the target is 475 versus insulin 439, so it is rising again. The slow response eventually decays and insulin turns down for the second time. At higher doses, the product and square change the relative contributions, allowing the dip to grow disproportionately. The exact [drive records](../../output/orion-double-peak-20261214/drive-terms.json) retain the original terms and the floor.

As a check we separately zeroed the transient branch, the sustained branch, the product and the square. Each change lost the joint landmark match on all six traces in both fits. In A, removing only the product changes the 150 g forecast over minutes 41–58 from a fall of 11.8 to a rise of 64.0. Removing only the square leaves insulin at 186 at minute 95, down from 282 at minute 58. These are free simulations at fixed remaining coefficients. They explain this solution. They cannot establish necessity after refitting, biological identity or a minimum state count.

## Evidence and limits

The table shows the original unshifted events. Times use each curve's own first peak, trough and main peak, in minutes after ingestion starts. Drops are positive magnitudes in pmol/L. The last column measures the **signed** change at the observed pair of times in A and B.

| Meal | Observed times | A times | B times | Observed drop | A / B drop | A / B change on observed clock |
|---|---|---|---|---:|---:|---:|
| 30 g | 35, 42, 111 | 36, 44, 113 | 36, 44, 113 | 0.32 | 0.31 / 0.29 | −0.24 / −0.22 |
| 60 g | 37, 44, 106 | 38, 45, 107 | 38, 45, 107 | 0.73 | 0.67 / 0.68 | −0.57 / −0.58 |
| 90 g | 38, 46, 101 | 38, 48, 102 | 38, 48, 101 | 1.52 | 2.44 / 2.53 | −2.18 / −2.25 |
| 150 g | 41, 58, 95 | 38, 53, 97 | 38, 53, 97 | 14.25 | 18.55 / 18.42 | −11.81 / −11.51 |

The original forecast rises over all four observed dip intervals, including +105.37 at 150 g. There is a separate small initial transient at 30 g in D-33. Counting arbitrary extrema would credit the wrong feature. The new fits still underestimate the 150 g first peak by about 40–46 pmol/L. Lower-dose main peaks can be too high. The tiny simulated 30 g dip is not evidence that the effect would be resolvable in noisy measurements.

| Measure on training | D-33 | A | B |
|---|---:|---:|---:|
| Overall NMSE | 0.03585 | 0.03611 | 0.03577 |
| Insulin NMSE | 0.03750 | 0.01577 | 0.01231 |
| Plasma glucose NMSE | 0.02938 | 0.03060 | 0.03125 |
| Disposal NMSE | 0.04068 | 0.06198 | 0.06377 |
| 150 g insulin RMSE | 58.76 | 32.31 | 26.32 |
| 45 + 45 g, 60 min apart, insulin RMSE | 18.39 | 16.71 | 15.42 |
| 30 + 60 g, 120 min apart, insulin RMSE | 11.69 | 16.51 | 16.72 |
| 90 g plus infusion, insulin RMSE | 16.34 | 12.38 | 9.53 |

Insulin RMSE improved on every single meal. Double meals are a separate challenge. Neither fitted model accurately reproduces every second-meal response. The original overall and per-event limits let declines in one output hide behind gains in another. The direct plasma glucose coefficient inside B is now negative while other glucose contributions are positive. Inspect the full glucose response before assigning a physiological meaning to an individual term.

## Refit protocol and feedback

The [phase test](2026-12-14-orion-phase-separation.md) used insulin slopes to request a joint dependence on existing signals. We supplied a finite menu of equation families for the exploratory test. The runtime constructed the graphs, fitted the full system, checked nested equality, replayed the solutions and computed the flags. It did not discover the menu by itself. The original 12 fitting trajectories alone were available. The four other training trajectories, official validation and test remained closed. No LLM calls were made.

- **Families.** We tested the same equations, quadratic interactions among current glucose signals and existing memory, a transient from positive high-pass glucose plus sustained glucose, and two- and three-stage meal filters plus sustained glucose. Only the three-stage filter passed the joint shape checks from both starts. The fixed graph and quadratic search did not settle. The glucose-only extension produced extra extrema and missed the measured 150 g direction. The two-stage meal fit settled, missed smaller dips and failed the positive intervention audit. A separate shape-emphasis run without relative loss limits did produce both peaks on all six events with a two-stage filter from one start, but missed protections and hit the evaluation limit. This rules out concluding that three meal stages are required.
- **Optimization.** Two different starts per graph, including initial insulin relaxation times of 3 and 10 min. The first stage used 110 least-squares evaluations with soft penalties. All reached the limit. The second used constrained SLSQP up to 160 iterations with a two-substep RK4 search and the fine-grid reference budgets. The shape-emphasis diagnostic separately allowed 100 evaluations. The search limited insulin relaxation to at most 2 per minute, below the original D-33 rate of 8. The zero-gain nesting check uses the actual original coefficients. These searches do not establish optimality or rule out the simpler families.
- **Checks.** Independent 8 and 16 substep rollouts, sampled domains, mechanism and intervention checks including the infusion, overall NMSE within 1%, individual events and insulin phase MSE within 10%, original timing and height limits, at least 5% improvement in the dose-balanced shape score and two locally successful stops within 5% in NMSE. The additional exploratory test requires two peaks with prominence at least 0.1 pmol/L, first peak to trough and trough to main peak at least four minutes apart, landmark times within ten minutes, dip magnitude between half and twice the measured drop and the correct direction at the measured landmarks. All shifted meals must pass. Similar NMSE is not coefficient identification.
- **Per-output follow-up.** Constraining each output to within 10% while keeping the aggregate limit produced all six peak pairs in both runs, but missed the 90 g dip size. With explicit local dip inequalities one start passed all tests individually (NMSE 0.03218, insulin 0.01953, disposal 0.04471). The other failed even after [staging the constraints](../../output/orion-double-peak-20261214/staged/summary.json). With only 1% target slack the fits lost the dips, and with simultaneous dip constraints neither start qualified. Feasibility at that tighter limit remains unresolved.

**Recommendation to Astra.** Include a finite transient driven by ingestion, a sustained glucose-dependent branch, and the interaction and curvature as optional terms. Test them against shorter filters under the same per-output protections. First try decoupling the disposal readout from the insulin memory representation or refitting it conditionally, keeping the dip intervals and the split meals protected. The experiments here support a search direction. They do not justify mandating a new physiological compartment or promoting a fitted model.

## Reproduction

From the project root with the upstream local receipts, run the following. The scripts verify pinned inputs and resume completed searches. The assessment contains the exact equations at `models.meal3.formula` and both fitted vectors at `models.meal3.modes.joint.branches`. Generated artifacts remain outside Git.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src:.
.venv/bin/python -m scripts.assess_phase_separation
.venv/bin/python -m scripts.assess_double_peak --workers 4
.venv/bin/python -m scripts.stage_double_peak --workers 2
.venv/bin/python -m scripts.report_double_peak
.venv/bin/python -m scripts.explain_double_peak
~~~
