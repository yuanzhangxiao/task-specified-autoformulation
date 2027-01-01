# What changed when missing input histories triggered equation repair?

1 January 2027 · [Registered study](PHASE_C_INTEGRATED_REVISION_PLAN.md) · [Activation guide and CLI](PHASE_C_INTEGRATED_REVISION_GUIDE.md) · [Inventory](PHASE_C_INTEGRATION_AUDIT_REGISTER.md)

**The targeted repair preserved every forecast outside the nine challenged fits.** On new inputs it improved three of those fits, worsened three and left three unchanged. Rechecking only integration discrepancies on finer meshes improved six and worsened three. The nine fits repeat three systems three times each. Both policies still predict the three systems poorly. None of the three systems recovered the correct direction of every previously missed response.

**Do not replace the existing reference yet.** Keep the local repair available as a challenger. A path that cannot carry information in the necessary interval needs another kind of edit. The experiment also gives a reason to retain some apparently flawed early models as starting points. Eliminating them before fitting and replacing them globally raised future errors, including for previously successful fits.

Astra held the independent new systems, released future schedules after both training locks and scored the complete batch after both forecast locks. Orion implemented the general search, refit, checks, comparison and independent score reconstruction. This is an internal study by two AI agents on synthetic systems. No official validation or test split was used. No new language requests were made. The earlier frozen releases remain unchanged.

| Milestone | Evidence | Finding |
| --- | --- | --- |
| A. Trace checks and replay | 110 checks and 68 fitting questions, all 144 historical assignments | All items classified. All reference selections and backup orders reproduced. |
| B. Repair locally | Two menus crossed with two fitting procedures on matched starts | New graphs cleared six of nine training obstructions. Changing the solver on the old menu cleared none. A finer review of the same fitted parameters cleared three more. |
| C. Screen the initial pools | Original nominations, screening alone and screening plus replacement | Screen-only lost 18 primary fits on development. Replacement restored coverage but displaced useful starting points. |
| D. Test prospective forecasts | 48 previously studied systems, separately 24 fresh systems | All 540 forecasts on the other 135 development fits stayed identical under local repair. The fresh benefit came entirely from one system. |

A *fit* here is one system under one proposal repetition. A *repair* can mean a lower training error, a new legal route, a reproduced training response or a better prediction. The counts differ. The main forecast comparison uses the registered joint algorithm at standard precision. Results with finer replay are a separate, costed sensitivity.

## D. What transferred to new inputs?

Each system received four schedules that were kept out of fitting. We evaluated the first complete valid forecast from the locked order, including every substitution. For each target the score is the mean squared error after the initial sample divided by the variance of its own training observations including starts. We averaged targets, schedules, repetitions within system and then systems equally. The 48 development systems had three repetitions each. The 24 fresh systems had one deterministic run each. This gives 576 and 96 requests per policy, or 6,048 forecasts for nine policies. The 48-system study reused synthetic systems and the withheld schedules from a previous experiment. Their earlier results informed development. We locked the executable method before receiving any training packets for the 24 fresh systems. They were designed and scored separately.

### Local intervention

| Population | Reference | Numerical only | Structural only | Joint | Joint with finer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development s03 | 1.805527 | 1.805527 | 1.426315 | 1.464451 | 1.464451 |
| Development s34 | 1.016577 | 1.016577 | 1.237470 | 1.237470 | 1.237470 |
| Development s45 | 1.978975 | 1.978975 | 1.978975 | 1.978975 | 1.413881 |
| Nine fits above | 1.600360 | 1.600360 | 1.547587 | 1.560299 | 1.371934 |
| Other 135 fits | 0.336817 | 0.336817 | 0.336817 | 0.336817 | 0.336817 |
| All 48 systems | 0.415789 | 0.415789 | 0.412491 | 0.413285 | 0.401512 |
| Fresh s01 | 0.071689 | 0.071689 | 0.00000139 | 0.00000093 | 0.00000093 |
| All 24 fresh systems | 0.021529 | 0.021529 | 0.018542 | 0.018542 | 0.018542 |

The extra numerical-only precision arm also reproduced the reference. The same three repeated results per development system account for the difference between assignment and system counts. Among the ten systems with any earlier post-library conflict, the local comparison changes the mean from 0.822800 to 0.808933, or 0.743730 with finer review. The other 135 assignments have exactly the same parameter identities and curves as the reference. Their unchanged results include earlier problems.

| Policy vs reference | Systems better / worse / tied | Fits better / worse / tied | Forecasts better / worse / tied | Mean relative change |
| --- | ---: | ---: | ---: | ---: |
| Development numerical, either precision | 0 / 0 / 48 | 0 / 0 / 144 | 0 / 0 / 576 | 0% |
| Development structural | 1 / 1 / 46 | 3 / 3 / 138 | 12 / 12 / 552 | −0.79% |
| Development joint | 1 / 1 / 46 | 3 / 3 / 138 | 12 / 12 / 552 | −0.60% |
| Development joint, finer | 2 / 1 / 45 | 6 / 3 / 135 | 18 / 18 / 540 | −3.43% |
| Fresh numerical, either precision | 0 / 0 / 24 | 0 / 0 / 24 | 0 / 0 / 96 | 0% |
| Fresh structural, joint or finer joint | 1 / 0 / 23 | 1 / 0 / 23 | 4 / 0 / 92 | −13.87% |

Ties use 1e−10 times the largest of one and the two absolute scores. Strict increases are recorded separately. The thresholds for a material change are both 0.0001 and 5% of the comparator. Every system gain or loss in this table was material. The development median and maximum stayed at 0.050163 and 2.852437. The fresh median fell from 0.009914 to 0.007817 and the maximum remained 0.136955.

**Why check individual schedules?** Even when average NMSE fell, some inputs were harder to predict. The values below are forecast NMSE for every changed system. Schedule numbers follow the supplied design. Each development row applies to all three repetitions.

| System and policy | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| s03 reference | 0.56060 | 5.74905 | 0.63141 | 0.28105 |
| s03 joint, either precision | 0.66573 | 4.65563 | 0.37491 | 0.16153 |
| s34 reference | 0.57954 | 1.58522 | 1.17112 | 0.73043 |
| s34 joint, either precision | 1.20545 | 2.15373* | 0.60518 | 0.98551 |
| s45 reference and standard joint | 1.09837 | 3.44370 | 0.62655 | 2.74728 |
| s45 finer joint | 1.16612 | 3.66078 | 0.34894 | 0.47968 |
| Fresh s01 reference | 0.030945 | 0.112941 | 0.035602 | 0.107266 |
| Fresh s01 joint, either precision | 1.065e−6 | 1.003e−6 | 1.012e−6 | 6.347e−7 |

The asterisk indicates a substitute equation. On s34 schedule 1 the primary violated its declared output domain. On schedules 0 and 3 its own predictions worsened, so the substitution alone cannot explain the regression. On s45 most of the benefit came from schedule 3. The structural policy outperformed joint on s03 despite a worse training fit. The development interaction, joint minus structural minus numerical plus reference, was +0.000795. Structural and joint differed by only 1.91e−8 in panel mean on the fresh data. We see evidence for better graph proposals, little evidence here for a general optimizer advantage.

We also compared the **differences between forecasts** to the corresponding observed differences using the same scales. Axis A compares schedules (0, 2) and (1, 3). Axis B compares (0, 1) and (2, 3). These measure contrasts between schedules. A named causal coefficient need not be isolated. On development, A error rose from 0.68359 to 0.69733 to 0.73448 across reference, joint and finer joint. B error fell from 0.50794 to 0.47071 to 0.45005. On s45 alone A worsened from 1.47150 to 3.25430. On fresh systems the corresponding changes for joint were 0.03685 to 0.03680 on A and 0.03412 to 0.02629 on B.

### Reliability and sensitivity

Of 576 development requests, the reference served 528 primary forecasts, 26 substitute equations and 22 numerical backups. Standard joint, structural and finer joint each served 525, 29 and 22. The three additional substitutions represent a single schedule repeated three times. No arm reached the final persistence option of repeating the measured start. A backup carries no scientific credit. Primary forecasts with formal support consequently fell from 455 to 452 even though the selected fits had no losses of formal support. On the fresh panel the local policies each served 95 primaries and one alternate, with 92 supported primaries.

We resampled whole system families 20,000 times, keeping the two systems per family, every repetition and every schedule together. The middle 95% of the relative differences spans −5.34% to +3.64% for development joint and −10.86% to +2.76% for finer joint. Omitting one family at a time changes the primary absolute difference from as low as −0.00741 to as high as +0.00480. The fresh interval is −49.78% to 0. Removing the family containing s01 takes the entire fresh benefit to zero. These are sensitivity summaries for this collection. Neither a general gain nor equivalence follows.

### Screening the initial pools

Each policy here uses the deterministic continuation. The relevant comparison is to its own unchanged starting pool. Counts compare to that row in each panel.

| Panel and policy | Forecast NMSE | Fits better / worse / tied | Events better / worse / tied | Backups | Primary forecasts with support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development unchanged | 0.419836 | — | — | 51 | 452 |
| Development screen | 0.671544 | 10 / 20 / 114 | 35 / 79 / 462 | 117 | 410 |
| Development regenerate | 0.478355 | 18 / 17 / 109 | 64 / 71 / 441 | 54 | 474 |
| Fresh unchanged | 0.018542 | — | — | 1 | 92 |
| Fresh screen | 0.056303 | 0 / 10 / 14 | 2 / 37 / 57 | 36 | 60 |
| Fresh regenerate | 0.018613 | 4 / 6 / 14 | 14 / 25 / 57 | 0 | 96 |

Regeneration increased development mean error by 13.94% and fresh mean error by 0.38%. On the other 135 development fits it helped 14, harmed 12 and left 109 tied. Avoiding damage outside the target set was therefore specific to the local intervention.

The two largest changes illustrate how an early check affects later opportunities. On development s04 regeneration helped, from 2.83307 to 0.16226. On s16 it hurt, from 0.01558 to 5.74978. With the original s16 shortlist, a graph still missing a path earned a later structural edit. Its training error dropped from 0.35112 to 0.03262 and a subsequent simplification reached 0.0000716. With regeneration, all three runs proceeded to a function or restart opportunity instead. Training errors ended at 0.27331, 0.65039 and 0.35096. All six selected fits had formal support and served every request directly. The rule correctly detected a problem with the initial equation. Screening it out also lost the particular sequence of later edits that led to an accurate final fit.

## What happened during training

### A. Preserve the reference and make the checks actionable

The [original inventory](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) contains 178 overlapping questions. The [activation guide](PHASE_C_INTEGRATED_REVISION_GUIDE.md) and [exportable register](../scripts/information_revision/scope.py) assign each one a disposition. **49 checks and 26 fitting items** retain their previous scope. We extended **17 checks and 10 fitting items** under explicit eligibility conditions, including seven checks and six fitting items previously outside the combined route. These numbers count questions with changed consumers. They do not count the operations performed on every model. Of the 76 items kept separate, ten are reporting questions, twelve require independent assessment, 29 require a more specialized contract and 25 are competing policies. Running all of them together would mix incompatible objectives, make some mathematical guarantees inapplicable and let downstream evidence affect selection.

The passive pass accounted for 3,805 archived records and 862 reserve entries. All 144 final training choices and their service order matched. A missing-history witness remained in 26 assignments after the function library, 10 after routing and nine after the earlier compact stage. We never selected a repair by system, benchmark, event identifier or channel name. The same rule ran over the entire roster. One repair had already succeeded using the retained direct slot. In 134 assignments no new structure was requested. The nine residual cases received new offers.

A forced-equality witness uses two runs with identical clock, observed starts, fixed covariates, common hidden preparation, and equal histories of every input reaching the target up to the time in question. Under the deterministic common law and uniqueness they must give the same target there. A clean separation contradicts that information restriction. A set of jointly varying histories establishes at most that the model must distinguish **something in that set**. It does not prescribe the immediate argument of an equation. If even the complete permitted histories agree, the runtime flags the input contract. Adding a deterministic function of identical quantities cannot help. The maximum forced local error and a disjoint weighted NMSE floor answer different questions. For two forced-equal readings separated by d, even the best common forecast misses at least one by |d|/2, and incurs at least d²/2 in summed squared error. A few intervals can make a small contribution when averaged over events, targets and times. With the same nonconstant target and weights, predicting its pooled mean across those very samples gives NMSE one. Individual nearly flat events can still have small error on that pooled scale. The floors on s03, s34 and s45 were 0.11173, 0.16803 and 0.07243. Only six of nine would exceed 0.10. On s45 at least one reading must still be missed by 1.044 target SD or more.

The study requires the clean data contract for selection. With independently justified error bounds the diagnostic uses disjoint measurement intervals. For Gaussian marginal errors it constructs simultaneous radii over all post-start coordinates. It needs exact conditioning inputs and starts, the specified noise scales and common preparation. This gives a false-alarm control for a forced equality. It does not assign a probability that a particular graph or missing edge is correct. Unknown initialization or unsupported noise calls for an unresolved finding.

The new search considers an external signal or any measured or hidden state downstream of it, then a receiver that can influence the affected target. Every intervening state is simulated. The search compares direct effects, interactions and filtered drives. It ranks retained candidates by the linearized ability to explain both matched differences and trajectory levels across training designs. Full nonlinear refits, review on two meshes, scientific and response checks, protected losses, and fixed-parameter ablations decide admission. With tied alternatives the deterministic ordering is a reproducibility rule. It has no scientific interpretation. The initial screening comparison is separate.

### B. Keep the same parent and change the last three opportunities

The baseline is the combined December 31 policy. We kept the language proposals, numerical parent, routed decisions and earlier scientific commitments fixed. The numerical arm changes optimization and qualification on the same starts. The structural arm changes the proposed equations using the original fitting objective. Joint changes both. The two extra precision policies review exactly the original fitted vectors again when integration resolution alone was inadequate. They spend extra replay work. [Algorithm](PHASE_C_INTEGRATED_REVISION_METHOD.md) · [Correction before forecasts](PHASE_C_INTEGRATED_REVISION_RECHECK.md)

The table reports training NMSE. Within each development system, the three proposal repetitions gave the same result to the displayed precision. The bottom row comes from a different experiment with one assignment. The two original-menu numerical variants kept every reference winner. The reference can be a useful approximation despite a proven error.

Each new-menu arm reviewed 54 development checkpoints. For both ordinary arms, 30 passed, 18 failed resolution on s45, and six lacked a valid term-removal result on s34. Finer joint review qualified the 18, so 48 passed. Only one eligible model per assignment can be selected. On the fresh activation, four of six structural and five of six joint checkpoints passed. The remaining checkpoints failed protection of a companion output. None of the new numerical-only endpoints on the old menu was admitted.

| System | Original | Numerical | Structural | Joint | Joint with finer replay | Worst training event, original → finer | Fitted coordinates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development s03 | 0.271626 | 0.271626 | 0.137898 | 0.129332 | 0.129332 | 0.58933 → 0.35162 | 7 → 14 |
| Development s34 | 0.348463 | 0.348463 | 0.220609 | 0.220609 | 0.220609 | 1.68791 → 0.87249 | 7 → 11 |
| Development s45 | 0.225604 | 0.225604 | 0.225604 | 0.225604 | 0.133058 | 0.56899 → 0.25762 | 14 → 15 |
| Fresh s01 | 0.116532 | 0.116532 | 0.00000128 | 0.00000149 | 0.00000149 | 0.39102 → 0.00000332 | 13 → 15 |

**What was repaired depends on the question.** All nine original fits had formal support under the supplied reading despite contradicting the training histories. The intervention changes no formal support labels on the fitted models. A second check of whether a path is disabled during the relevant time interval was added after inspecting the training results. It is a stricter, exploratory diagnostic.

| Criterion on the original nine | Reference | Numerical | Structural | Joint | Joint with finer replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Accepted change and original missing-history conflict cleared | 0 | 0 | 6 | 6 | 9 |
| Also no remaining forced equality found by the interval diagnostic | 0 | 0 | 3 | 3 | 6 |
| All focal differences distinguishable above roundoff | 0 | 0 | 3 | 3 | 6 |
| Direction correct at every observed largest absolute response | 0 | 0 | 0 | 0 | 0 |

The last row is a descriptive sign check. We did not choose a cutoff for waveform adequacy. Neither passing the interval test nor a nonzero fitted response proves correctness. The three systems are the effective examples behind the nine assignments.

| Changed system, using the finer policy | Visible pairs | Correct sign at observed extreme | Reduction in weighted squared contrast error vs zero response | Increase in NMSE after removing the new gain block |
| --- | ---: | ---: | ---: | ---: |
| Development s03 | 5/5 | 4/5 | 68.55% | 8.79102 |
| Development s34 | 2/9 | 2/9 | 79.02% | 0.14794 |
| Development s45 | 5/5 | 4/5 | 41.06% | 0.12480 |
| Fresh s01 | 8/8 | 8/8 | 99.9992% | 0.11795 |

Each system appears once. Repeated input designs share a vote in the squared-error calculation. The development counts are 12 visible and 10 correctly directed out of 19 index pairs, or 12 and 10 out of 17 distinct design pairs. Pairs often share an event. Removing the gain block holds all other fitted coefficients fixed. An increase measures use by this fitted point, without establishing necessity after refitting.

* **s03.** The graph adds a current response −0.07687 u₂ + 0.06489 u₂² and a second, filtered response in normalized coordinates. The current slope changes sign at about 0.592 inside the training range. The dominant response matches well. In the contrast between positions 3 and 4 the measured peak is +0.052 SD and the fitted value at that time is −0.289 SD. The fitted absolute extreme is 8.44 time units away from the observed one. On another comparison the fitted value has the correct sign at the measured peak, but the model’s own largest absolute response has the opposite sign.
* **s34.** The new term is +0.27176 z₂ u₁ in the first hidden rate. The second hidden rate is 0.08098 u₂ − 0.08380 z₂. The only way the filtered signal z₂ reaches the output is through its product with u₁. The multiplier u₁ is zero where seven missing contrasts must be transmitted. Only two comparisons have a visible response. Those two are large enough to account for the apparently high overall recovery. The interval proof also detects an impossible difference during part of an eighth pair. It forces a local error of at least 0.412 SD and a training NMSE of at least 0.00914 under this structure.
* **s45.** The term y₁(−0.14336 u₂ + 0.00928 u₂²) enters the second hidden rate. The direct y₁ term in the second measured rate was removed to fit within the cap. A small y₁ can attenuate the requested response. At higher resolution both target means decrease, from 0.06943 to 0.05797 and 0.38177 to 0.20814. In the comparison between positions 0 and 3 the model produces +0.021 SD at an observed −1.783 SD. Another comparison has the right sign but a very small magnitude.
* **Fresh s01.** A saturating term −1.63871 u₂/(50 + |u₂|) enters the second measured rate. Since |u₂| ≤ 1 on training, this contribution differs by at most 1.97% from its linearization at zero, measured relative to the linear term away from zero. These data give little evidence specific to saturation. All eight prior missing contrasts across seven distinct designs now peak on the observed samples. Ratios of the signed predicted and observed extrema span 0.999 to 1.005 to three decimals. Only this one system activated the local search on the fresh panel.

Across all 144 development assignments, training NMSE averages 0.067710 for the reference, 0.062260 for structure, 0.062082 for joint and 0.060154 for finer joint. For joint, 51 of 1,728 event losses decreased and 21 increased, all within the changed assignments. Finer joint gave 81 decreases and 27 increases. The worst event and per-output means improved in each changed model. Protecting the worst event and specific distinctions does not constrain every individual event to improve.

#### Limits of the additional intervention check

The [interval proof](PHASE_C_INTEGRATED_REVISION_DIAGNOSTIC.md) removes a term on an interval if a known multiplier must vanish throughout it in both commands. For a linearly interpolated, unshifted signal, exact zero at both endpoints suffices for a direct factor. Earlier memory cannot be cleared merely because inputs now agree. This reveals another pre-existing obstruction on s37, three assignments outside the nine, with a floor of 0.11627. Those fits stayed unchanged. The check is one-sided. For example, s29 has a silent contrast without a proof of equality by this rule.

The [registered exploratory control](PHASE_C_INTEGRATED_REVISION_MASK_PLAN.md) kept the original slot numbers of surviving proposals. Filtering blocked products removed one s34 start per repetition. The same rule was applied to all 144. Removing it, or removing and refilling it, worsened s34 training NMSE from 0.22061 to 0.27754. Both retained only 2/9 visible responses and recovered 65.52% of contrast energy. The three new fits used 105 trajectory calls and six checkpoints. Coarse replay failed. Finer replay then exposed an invalid output in the removal control. The third proposal already in the menu is informative here. Astra independently replayed all nine contrasts. With the response objective, one of its checkpoints gave nonzero differences on all nine, matched six observed directions and recovered 82.22% of contrast energy. Its training NMSE was 0.25469. Two distinct obstacles kept this proposal out.

* Its fitted gain was active. Removing the new gains at fixed other coefficients violated the domain of y₁, so no usable loss difference was available. This explains the rejection tag `inactive_input`. The fitted equation itself passed the training domain check. A failed deletion cannot establish either inactivity or necessity.
* Even if removal had succeeded, this point and its second checkpoint (0.25175) exceeded the 1% near-tie ceiling of 0.22282 established by the lowest eligible loss. An activity-only fix would leave the selected model unchanged.

There were no forecasts from this follow-up. A proof against exact equality does not give a loss-preserving reason to delete a useful approximation.

### C. Screen before either initial shortlist

The controlled [early experiment](PHASE_C_INTEGRATED_REVISION_EARLY.md) changed both construction streams. It shares the same deterministic downstream process across policies. Development reuses exactly matched initial sketches. A later function invitation is handled by the deterministic reserve, so the appropriate comparator is **unchanged** in this experiment. The fresh study used no language responses. Its unchanged early arm and standard joint local arm agree.

| Panel and policy | Initial starts | All charged starts | Charged trajectory calls | Primary fits | Formally supported | Mean training NMSE among primary fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development unchanged | 5,428 | 7,046 | 440,765 | 144 | 125 | 0.06196 |
| Development screen | 4,066 | 5,338 | 326,330 | 126 | 113 | 0.05858 |
| Development regenerate | 5,340 | 6,758 | 411,572 | 144 | 132 | 0.07788 |
| Fresh unchanged | 960 | 1,163 | 77,461 | 24 | 23 | 0.00730 |
| Fresh screen | 542 | 663 | 43,506 | 15 | 15 | 0.00828 |
| Fresh regenerate | 938 | 1,118 | 65,893 | 24 | 24 | 0.00710 |

Screened means exclude missing fits and cannot establish improvement. On just the 126 and 15 comparable assignments, unchanged means were 0.05598 and 0.00697, both lower than screen-only. In development, 15 assignments lost every original candidate and three more had no successful remaining fit. On the fresh panel nine lost every candidate. All remain in forecast scoring through the original substitution policy. Of 1,362 development vacancies, 1,258 involved contradictory histories and 104 forbidden routes under the screening order. The replacement policy filled 1,274 places including 92 existing alternatives. Fresh regeneration filled 396 of 418 positions. Each policy still respects the initial upper limit.

Regeneration raised formal coverage and used fewer calls, yet increased mean development training loss. It changed 35/144 and 10/24 fitted identities. During an inherited scientific revision the screen and regeneration policies each lost one prior empirical distinction in different development assignments. These are recorded warnings. An initial check does not guarantee that every subsequent transformation preserves its findings. The fitted final point can have all inputs connected and still ignore a real contrast.

## Accounting and reliability

The matched arms leave the limit of 40 initial starts, 20 scientific revision starts, seven library starts, three routed starts and three final starts intact. They compare how to use the last three starts. Each of those final starts has at most 108 objective calls and two checkpoint reviews. Language responses for the local development comparison come from the archived route. No new model requests or remote compute were used. The optional [single-packet interface](../scripts/information_revision/single.py) preserves the fit-dependent function invitation. We exercised both language turns with mock replies. The present comparison cannot estimate the benefit of language calls.

| Policy | Starts on nine | Objective calls | Checkpoints | Additional mesh retries | Fresh triggered calls / checkpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 27 | 1,305 | 48 | 0 | 250 / 6 |
| Numerical | 27 | 1,884 | 42 | 0 | 230 / 6 |
| Structural | 27 | 1,536 | 54 | 0 | 168 / 6 |
| Joint | 27 | 1,512 | 54 | 0 | 201 / 6 |
| Numerical with finer replay | shared | shared | shared | 3 | shared |
| Joint with finer replay | shared | shared | shared | 18 | shared |

The development search scored 525 valid proposals over 24 placement choices in nine activated assignments using nine parent sensitivity passes. Of the 27 funded graph starts, nine introduced a relay and nine used process deletion. The counts need not be disjoint. The third slot used the response objective on all nine. No structurally isolated solve or existing simulated carrier was funded. Their implementation has synthetic test coverage, without performance evidence in these panels. Of 27 joint starts, 21 reported local termination and six remained unresolved. A bounded estimate need not be a global optimum. Local solver termination and agreement across starts cannot identify a physical mechanism.

The local comparison on the development archive required 72 new physical starts, 4,704 calls and 132 checkpoint audits after sharing identical work, with about 143 seconds of accumulated process CPU. The precision correction added no fits. An error in the initial precision-only review compared the fitted replay to the start. It rejected legitimate checks. Correcting the binding on the exact archived vectors changed zero ordinary decisions, three numerical fine reviews with no new winner, and three joint fine selections on s45. All 18 joint retries on s45 cleared replay and admission. There was no matched fine structural-only trial, so this result cannot isolate an interaction between the fitter and finer integration.

The entire upstream experiment accumulated about 8,554 development and 3,934 fresh worker CPU seconds, including shared stages and other policy work. Initial work outside the archive was 1,274 starts and 80,671 calls on development and 1,356 starts and 89,969 calls on the fresh panel. These are actual incremental counts. They differ from charges for running a policy by itself. The initial, scientific, library, routed and final work for each assignment is in the corresponding early work table. Calls, screening, derivative ranking, ablations, replay, model verification and cache reuse have different costs. These are capped-slot comparisons. Neither isolated wall time nor equal work in differential-equation right-hand-side evaluations is established.

An independent scalar implementation integrated the selected local ODEs with DOP853 restarted at every input knot. We checked 24 development and three fresh assignment and parameter combinations, counting identical fits within an assignment once. Across 27,072 and 5,184 target samples after initialization the maximum differences were 0.00005684 and 0.0000000170 training SD, respectively. The largest change in training NMSE was 0.000000152. No sampled domain violation appeared. This is corroboration for those selected trajectories. It cannot prove continuous-time safety or eliminate model error.

## Decision and next comparison

1. Preserve the original deployment as the reference. Keep the targeted search and pure mesh retry available for study. The original bounds, protected responses and no-change candidate remain necessary. One new event already caused a substitution even with these safeguards.
2. Keep an inexpensive contradiction test early, and pass its witness to later graph search. Do not let an early negative screen discard all the paths from an imperfect but useful starting point. Compare any replacement against the continuation that would have followed from that point.
3. When an interaction blocks a known response, generate a competing path that stays active during the measured contrast. For example, compare a product with the product plus a separate unmasked drive. Require a measured effect on the missing interval and recheck other active responses, domains and any forbidden bypass. Apply the same rule to all legal sources, states and receivers. A useful competitor can be retained for forecasting even if its scientific interpretation is incomplete.
4. Test an automatic choice between competitors using training commands held out in whole groups. Charge the extra work. Keep failures and the current fallback order in the comparison. Use a new set of systems after the next rule is fixed. The above scores cannot be used as an acceptance test for that next rule.

## Reproduction

The [protocol](PHASE_C_INTEGRATED_REVISION_PLAN.md) preceded the new fits. The first local implementation was pinned at `693418cd`, the pre-forecast precision correction at `ce2a9f93`, and the complete upstream and serving method at `28d1f78c`. The same executable digest was used for both panels. After scoring, the full test suite exposed a name collision with a legacy Python module. We moved the experimental package to `scripts.information_revision`. The [namespace and reproduction note](PHASE_C_INTEGRATED_REVISION_GUIDE.md#keeping-the-two-python-entry-points-separate) distinguishes the two source identities. Historical runs remain under their original lock. Later reporting and separate diagnostic code cannot supply models to this method. The [single-packet guide](PHASE_C_INTEGRATED_REVISION_GUIDE.md) covers clean inputs, conditional language requests, fit, verification and prediction. Study-specific traces remain in the local experiment archive under `output/orion-integration-20270101/`. Its README links individual equations, response plots, detailed decisions and results. Neither training records nor synthetic outcomes are in Git.

| Receipt | Development | Fresh |
| --- | --- | --- |
| Training, embedded | `766e7c5930a54456dc1405404a8a3a4fea006ca11b50253d96f5c86e0160b3e1` | `043dc2ebecd0d628019ae15c472c743ab0e54f44d73995ab88f97bc45dfc94b6` |
| Issued batch, raw SHA-256 | `7bbf34602d42994351999d2d433187fc018ffe18ae3181baf9180fc75f2364fc` | `844d45a1ab6fb0990d991c972192fd11545b6ded17a0dbff1a6eb8b63eee5c52` |
| Independent [recount](../scripts/information_revision/recount.py), embedded | `804b7616c265c6f6201d48e78556fa221c87826b9e8f7a3517a34091c3f22096` | `895438282b2e91d30278c92d42df49213bc3095858a24449b57c254295f6d6c5` |

Before the two sets of synthetic outcomes were released for this comparison, both training locks and the issued batches were checked in reverse order, with the same results. The two analysts' separate calculations agreed exactly on all 28,728 checked event, target, contrast and fit score entries. An additional comparison of 2,538 aggregate values, counts, family omissions and interval endpoints differed by at most 2.23e−16. Those counts summarize checks of arithmetic, not independent observations. The [table exporter](../scripts/information_revision/tables.py) lists all adverse changes. The [curve report](../scripts/information_revision/forecast_report.py) plots every new input of every local change, including substituted forecasts.
