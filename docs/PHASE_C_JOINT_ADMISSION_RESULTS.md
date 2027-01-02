# Can a completed equation be accurate, responsive and nonnegative?

2 January 2027. Development study by Orion with independent input custody, simulation and scoring by Astra. Both are AI agents. The three synthetic panels had already been studied. The commands used for the primary comparison were new and hidden until the training decisions were sealed. No official validation or test packet was used. No language model was called for new proposals.

**The search found useful equations. The combined loss alone was an unreliable way to find them.** Using the same candidate graphs, the simpler loss produced a certified replacement on s34. Both losses found a much better measured-state equation on transfer s04. Neither replaced s37 in this trial. See [two separate follow-ups](PHASE_C_BOUNDARY_PORTFOLIO_RESULTS.md) for the s37 repair, the adverse s34 result on different commands and the final fixed-equation check.

## What changed

[Registration](PHASE_C_JOINT_ADMISSION_PLAN.md) · [Implementation and decision rules](PHASE_C_JOINT_ADMISSION_METHOD.md) · [Previous comparison](PHASE_C_GUARDED_COMPLETION_RESULTS.md)

We retained partial graphs and old fitting points as seeds, including points that were ineligible for deployment. The new search checked completed equations. It only ran with clean evidence that the pre-completion model missed an accessible input history, an outstanding sign obligation on the deployed service, and sufficient records to repeat three whole-group comparisons. The implementation has limits on the numbers of variables and processes. An invitation says nothing about feasibility of every future completion.

* **Guarded** retains the earlier deployed equation and its ordered backups.
* **Fixed** fits constrained versions of the inherited structures using the joint loss. Projection can remove incompatible terms. This arm reuses a subset of joint's work.
* **Levels** fits that set and additional proposals using trajectory NMSE plus one quarter of the normalized squared error on paired response curves. It checks response shape at admission.
* **Joint**, the registered primary, uses the same expanded menu, starts, sign constraints and admission tests as levels. During optimization it also rewards matching the levels of extrema, endpoint, early and late excursions and the dominant excursion. It penalizes approaching the prior mean, output, worst-event and feature error limits.

The expanded menu can change the shape of an existing term, replace a term with a boundary-vanishing interaction or fit a measured-only system when the public contract permits it. Coefficient signs and shared rates apply to the completed equations. On a nonnegative coordinate's zero face the field must point inward or be tangent. Exact checks on represented coefficients and a separate finite-time growth check certify supported structures for admissible forcing. A failed proof leaves an open question. A negative numerical replay is stronger evidence against that specific model. Neither mathematical check establishes a physical identity.

A training excursion is informative above 0.01 training SD. Capture requires a nonzero predicted extreme in a region where the observed absolute excursion is at least 80% of its maximum, the right direction there and a magnitude error at most the larger of 0.01 SD and 20%. A fit must retain earlier captures and their previously correct signs at the observed peaks. This leaves room for two lobes to exchange order. Forecast visibility uses a much smaller, numerical threshold.

The 48-system panel has three assignments per system. The 24-system and eight-system panels have one each. Of 176 assignments, **seven** entered the additional search, representing three distinct systems. The other 169 retained their previous services. The repeated assignments of s34 and s37 each gave the same decision. System labels appear here only to locate the evidence. They have no part in the algorithm.

## Training and selection

| System | Guarded NMSE | Fixed | Levels | Joint | Captured features before → after a change |
|---|---:|---:|---:|---:|---|
| 48-system s34 | 0.00269827 | same | **0.00239867** | same | 28/28 → 28/28 |
| 48-system s37 | 0.00449332 | same | same | same | 51/52 retained |
| Eight-system s04 | 0.23665210 | same | **0.00023790** | 0.00024663 | 13/51 → 51/51 |

“Same” means the prior service was retained. Read the per-arm `winner` and `changed` fields in the decision tables. The repeated `status` field is the action of the registered joint policy, even on rows describing other arms.

* On **s34** the old source at zero could be negative. For the replacement the source, in normalized input \(u\) and memory \(z\), is approximately \(0.15504027(u-0.47112506z)^2+0.00000268007z^2\). The proof uses the stored coefficients before rounding. Six of twelve processes now use saturation. Free coefficients increase from 13 to 19, with one latent throughout. Worst training-event NMSE rose from 0.01458204 to 0.01494589 inside the allowed margin. All 15 known constant-input violations disappeared on numerical replay. The smallest new sample was about \(4.87\times 10^{-6}\).
* On **s37** all 224 inspected full-data endpoints across both losses for one distinct assignment lost the same protected response. One joint endpoint reached 0.003414 NMSE and failed only that check. Enlarging a modest observed peak from about 0.052 training SD to 0.093 missed the capture tolerance. Admitting that point for its mean score would discard a training success. The five constant-input failures therefore remained in the original trial.
* On **transfer s04** the number of latent states fell from two to zero, the process count rose from 11 to 12 and free coefficients rose from 13 to 21. A measured interaction fit addressed a missing response. Both outputs improved. An observed-only realization is permitted here. This result does not establish whether hidden states exist in the generating process.

Each deployed family also had to predict three omitted training groups without a challenger failure. The s34 levels family won three groups, scoring 0.025228 vs 1.718001 for the restarted anchor. The s04 families both won three, scoring 0.038660 for levels and 0.303326 for joint vs 4.294712. The respective anchors failed two and four individual deliveries. These comparisons include failure penalties. The anchor was restarted within each complement. The grouping, base structure and invitation were inherited from training, so the figures describe stability conditional on them. They do not estimate the entire discovery procedure out of sample.

### A structural check on the transfer improvement

In the prior s04 graph the first measured state and its memory form a closed subsystem driven only by the first input. Its fitted equations in normalized coordinates were

\[
 y_1'=-0.125329y_1+0.071390u_1+0.052256z_1,\quad
 z_1'=0.251517y_1-0.267099z_1.
\]

With equal starts and the same first input, every coefficient vector on this graph predicts identical first outputs when the second input alone changes. The joint replacement lets that input act on the first target directly and via the other measured target. One term in the first rate is approximately \(-0.13691\,y_1u_2y_2/(0.01538+|y_2|)\). This example illustrates structural reachability. The evidence does not assign the improvement to this term alone.

The new sustained commands changed the second input at two fixed settings of the first. The two observed first-output contrasts peaked at 0.42872 and 0.46133. The old primary predicted zero on both. At the same two samples the replacement gave 0.44686 and 0.44937.

For two observations \(a,b\) that must share a prediction, the minimum of their average squared error is \((a-b)^2/4\), attained at the midpoint. Applying this identity to both disjoint pairs and every scored time gives a first-target NMSE floor of 0.650075 for this sustained batch. Giving the other target a perfect forecast still leaves an equal-target floor of **0.325037**. Actual sustained NMSE was 0.707334 for the prior and 0.003406 for joint. On the quiet design the corresponding equal-target floor is only \(9.67\times10^{-7}\). The same structural restriction can matter enormously or barely affect the mean, depending on excitation. These are post-release diagnostics. No new commands or outcome measurements entered search or selection. The lower bound applies to the specified missing path under shared preparation, deterministic dynamics and no other changed arguments.

## Prospective forecasts

Astra released three four-command designs per system after the full training lock. These tested small drives, sustained drives and competing peaks. All forecasts and an independent reverse-order replay were locked before reference release. The 960 distinct system–commands yielded 2,112 deliveries per arm including repetitions. NMSE excludes the exact start from error and uses each output's pooled population variance on training including starts. The average weights outputs, commands, batches, repetitions within a system and systems within each panel equally. Smaller is better.

| Panel | Guarded | Fixed | Levels | Joint |
|---|---:|---:|---:|---:|
| 48 systems | 0.32732284 | 0.32732284 | **0.32367767** | 0.32732284 |
| 24 systems | 0.04573120 | 0.04573120 | 0.04573120 | 0.04573120 |
| Eight systems | 0.06008780 | 0.06008780 | 0.02935919 | **0.02934987** |

The primary comparison changed only **one system**. On transfer s04, guarded → joint was 0.247335 → 0.001431 and levels reached 0.001506. Both changed arms improved all 12 commands and all 24 command–target errors versus guarded. The joint fit still predicted the wrong sign at the observed peak of two small effects on the quiet design. The earlier service predicted no such effect. Levels got one of the two signs right at the observed time, while the sign of its own largest excursion was wrong on both. For joint the observed peak changes of 0.00167 and 0.00095 had predictions of about −0.0000028 and −0.00000019 at those same times. A lower NMSE does not certify these weak responses.

Levels also changed **s34**. Its mean fell from 0.180429 to 0.005461. Ten of 12 commands improved and two worsened slightly on the competing-peak design, 0.006205 → 0.006320 and 0.008072 → 0.008103. Nine gains and neither loss exceeded both 0.0001 and 5% of the earlier error. One sustained command accounted for 98.8% of the total reduction. The previous equation had failed and a backup scored 2.075952. The new primary scored 0.000865. On the other 11 commands, where both primary models served, mean NMSE fell from 0.008109 to 0.005879.

The 24-system panel supplies a preservation check. No assignment opened this search. All other systems in the 48- and eight-system panels were unchanged. All three panels have median paired system change zero. Removing the only changed system in a given comparison removes its gain. Repeated starts, command slots and alternative objectives do not increase the count of independent successes.

## What happened to the three previously missed timings?

This table is retrospective. It uses the earlier s34 interventions that motivated the study. The time is the signed error in samples of the largest absolute paired response. Negative means early. The last two columns score the entire response curve.

| Earlier pair | Guarded | Levels | Joint | Guarded response NMSE | Levels response NMSE |
|---|---:|---:|---:|---:|---:|
| Ordinary A, 0→2 | −20 | **0** | −20 | 0.005715 | 0.002055 |
| Stress A, 1→3 | −16 | **−1** | −16 | 0.127893 | 0.062349 |
| Stress B, 2→3 | −21 | −21 | −21 | 0.057139 | 0.026591 |

In the last row the true early and late extrema are −0.21731 and −0.22305, separated by only 2.57% of the winning magnitude. The levels fit predicts −0.25388 at time 6.25 and −0.20246 at the true winner's time 11.5. It still prefers the early lobe. Its whole-event NMSE on the old stress design improved from 0.036436 to 0.015397. On the old ordinary design it regressed from 0.004386 to 0.004617 despite better response timing.

On new commands the levels fit brought four s34 response peaks closer in time and moved two farther away. One of the four improvements compares against a mixed primary–backup delivery. For s04 the joint arm improved four timings and worsened two among the responses visible in both predictions. A newly visible response is recorded separately. Peak sign, time and magnitude use sampled trajectories. Training capture and forecast visibility have different tolerances.

## Optimization diagnostic

At the same proposals and budgets, evaluating the two searches under each other's objective exposed numerical limitations. Of 70 full starts for s34, 54 conventional fits attained a better joint objective than the corresponding joint search. The figures were 28 of 56 on s37 and one of 12 on transfer s04. No joint search beat its matched conventional search on the conventional objective beyond the comparison tolerance. These counts use the best audited endpoints for each objective on the solver grid.

On the s34 start selected by levels, both solvers consumed 108 evaluations. The conventional endpoint achieved a joint objective of 0.00345. Joint search finished at 4.207 on that same objective. Elsewhere joint's lowest checked full-fit NMSE was 0.00283721 against a ceiling of 0.00283319. All 140 s34 joint endpoints failed the mean limit. The simpler fit on s34 demonstrates that a qualifying point exists. The optimization result cannot establish a conflict with the equations or convergence to an optimum. The [same-coefficient continuation](PHASE_C_BOUNDARY_PORTFOLIO_RESULTS.md) separately investigates this ambiguity.

## Work and verification

Levels and joint had 1,545 starts each including repetitions and complements, with at most 108 attempted evaluations and two endpoint reviews per start. They used 90,852 and 148,917 evaluations respectively. The 81 fixed starts are included in joint. The 3,090 logical slots correspond to 1,094 distinct optimizer jobs, 86,045 evaluations, 2,188 numerical audits and one unstable evaluation. The recorded distinct optimizer time sums to about 901 seconds. This is incremental solver work. It excludes inherited construction, proposal screening, independent replay and custody. See the per-panel training tables for 1,560 removal checks, screening, cache and runtime details.

Astra's released counts and the independent reconstruction agreed across 506,637 numerical comparisons within \(3.6\times 10^{-15}\). Independent DOP853 replay of all 336 deliveries on invited assignments differed from the issued curves by at most \(8.24\times 10^{-9}\) training SD. In the 48-system panel each of guarded, fixed and joint substituted 19 equations and one numerical backup. Levels substituted 16 equations and one numerical backup. The 24-system panel had eight equation substitutions per arm. The transfer panel used primary models throughout.

**Scope of a paired effect.** The runtime checks the entire known command before accepting an equation. Across arms and repetitions there were 6,288 pair records with a shared history beyond the start. In 73 records the forecasts differed during that history by more than \(10^{-10}\) training SD. These represented ten distinct design contrasts. All involved different served equations. The corresponding references agreed. This is a limitation of a service that can switch equations based on the future input schedule. It uses no future measured outputs. Count all deliveries for forecast accuracy. Require the same served equation before using a contrast as evidence of one model's response.

## Reproduction

Use the public training archive with the named digests in the [plan](PHASE_C_JOINT_ADMISSION_PLAN.md). The CLI `python -m scripts.joint_admission.single` supports `fit`, `fit --verify` and `predict`. Archived panel entry points are `panel`, `release`, `ledger`, `replay`, `objective_audit`, `retrospective` and `outcomes` in that package. The separate audit in `scripts.boundary_portfolio.recheck --study initial` reproduces the recorded comparisons and common-history checks. The local archive at `output/orion-joint-admission-20270102/` contains the commands, pins and tables. The combined audit at `output/orion-joint-continuation-20270102/` includes `reproduce.zsh`, `audit/EQUATIONS.md`, `audit/equations.json` and `audit/floors.json`. Each per-assignment record preserves the actual model identity even when repetitions share the same numerical equation. Generated data are excluded from Git.

| Record | SHA-256 |
|---|---|
| Training release, raw | `3826acc0e6872a14b02b75fb63abf79091485b42a973d2659c4ac01ea1aee14e` |
| Schedules release, raw | `4026de0b14257622f320709fb1d0c6b09a71522b072a55367208f3f4adb360fa` |
| Forecast submission, raw | `e1003ec9d920e3008263f554421dc5fe895fb0356f859173a4cadded7d44adcc` |
| Score release, raw | `f963150fa99552ccc88e094d4b9943e14c70c796aa79de4fa3c1ada403e7e1f0` |
| Independent reconstruction, embedded | `88ffdc98bb0620eb22c037bdf2229b87fb107cbfdce04f71ab620ee9fe70b6b9` |
| Service-history check, embedded | `a8cdaf80d73fc0381e9cd04995905006dd5a92fa14df4e32592b72ff8bb58046` |
