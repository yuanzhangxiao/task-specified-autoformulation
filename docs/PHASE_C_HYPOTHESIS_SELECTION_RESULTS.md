# What changed when scientific requirements guided selection?

26 December 2026 · [Plan](PHASE_C_HYPOTHESIS_SELECTION_PLAN.md) · [Algorithm and guarantees](PHASE_C_HYPOTHESIS_SELECTION.md) · [Earlier construction experiment](PHASE_C_FEEDBACK_PATHS_RESULTS.md)

**Keep the scientific check and the numerical forecast separate.** The new check caught the forbidden shortcut in the hybrid epidemic model in all three fits. The replacement introduced a delay but lost an essential part of the original mechanism. On binocular rivalry, protecting the two inhibitory loops recovered an interpretable alternative that had been passed over.

**The ranking rule changed 19 of 81 choices. In 18 of those 19, no eligible equation passed all the new checks.** Preferring fewer conflicts over any improvement in accuracy raised mean forecast error in all three candidate pools. Keep the best numerical reference available, label the scientific objections, and send the missing combination of requirements back to construction.

## What we compared

A **constructor** generates candidate equations. A **selector** ranks the fitted candidates. The fitting code, roster and numerical eligibility checks are unchanged from the earlier experiment. We reran interpretation, selection, rollout and evaluation. This isolates selection without introducing new fits.

| Candidate pool | Which additional equations were available? |
|---|---|
| F · input-driven | Deterministic search. A new hidden rate uses supplied signals and its own state. Output rates may already use other outputs. |
| D · coupled | Deterministic search. Also tries simulated targets as drivers of hidden rates, interactions between hidden states and processes shared by several balances. |
| H · hybrid | Up to eight slots from D are replaced by Qwen's graph proposals. The same deterministic fitter estimates their parameters. |

The same public requirements were interpreted for all three pools. The new Qwen readings never saw equations, observations or fit scores. For each public document, three seeds answered a checklist on connections between channels and three answered a checklist on feedback and shared processes. Two distinct seeds had to agree on a claim and cite the same public line. Agreement can still produce a mistaken interpretation.

Each pool had **20 charged opportunities** plus the same incumbent when eligible, for each of 27 assignments. We preserved failures, repeated starts and coefficients. This represents 540 charged slots per pool and 1,008 distinct optimizations across the three pools in the earlier experiment. Shared slots cost no extra optimization here. The new experiment added 54 Qwen3.8-27B calls on ACES, 102,744 tokens, 219 reported provider seconds and 99 simulations of fitting behavior. Budgets match in fitting opportunities. Total compute costs differ.

**Four selectors** ran on each pool.

1. **Original** chooses a parsimonious fit within a single band of the minimum training NMSE. The band width is the larger of 0.0001 and 5% of the minimum. The incumbent takes priority within the band.
2. **Earlier reading** puts the previous automated assessment before the original tie-break. It tests whether the original interpretation had enough information.
3. **Protected** applies the new interpretation. It excludes active forbidden bypasses, minimizes the number of conflicting requirements, then minimizes unresolved requirements. It applies the original tie-break within the best remaining tier. If every candidate is vetoed, it withholds endorsement and keeps the original prediction as a numerical reference.
4. **Near ties** applies the new scientific priorities only inside the original error band.

Each selector retained the evidence for competing equations. We grouped candidates by signed graph and check results up to hidden-state renaming, kept a representative of each group, and marked fits on the error versus evidence frontier. Group membership does not imply physical equivalence.

## Forecasts and scientific findings

For each system we fit eight training events and forecast the other eight, then reversed the split. Forecasts start at the permitted measurements and run without target resets. We include every requested event and every fallback. The two halves are a robustness diagnostic on familiar systems. The **full** recommendation uses all 16 training events. Its error measures reconstruction. No validation or test events entered this study.

| Fits ranked by | Omitted mean | Median system | Primary ODEs out of 144 | Full reconstruction | Full systems represented out of 9 | Full requirements represented out of 10 |
|---|---:|---:|---:|---:|---:|---:|
| F · original | .271715 | .089881 | 141 | .171904 | 0 | 1 |
| F · protected | .285536 | .173399 | 143 | .173026 | 0 | 1 |
| D · original | .242673 | .026176 | 140 | .161343 | 4 | 5 |
| D · protected | .269944 | .031229 | 141 | .201865 | 5 | 6 |
| H · original | .150690 | .026176 | 143 | .106220 | 4 | 4 |
| H · protected | .315571 | .031229 | 141 | .284179 | 5¹ | 6¹ |

The last two columns use **Orion's independent AI-agent review**, locked after selection and before Orion inspected the new errors. It used the literal public requirements and fitted equations. This is an evaluation of the proposed realization. It cannot establish the true hidden dynamics, and no human domain expert validated these grades. One system has two requirements, both of which must be represented in the same model.

¹ The hybrid gain rests on two inhibitory effects in binocular rivalry that have the right signs but an extremely weak response. Treating the mutual effect as unresolved would reduce H to **4 systems and 5 requirements**. In both D and H a representation gain on rivalry coincided with a new contradiction on chemotaxis, which previously had unresolved support.

| Omitted-event NMSE | F original | F protected | D original | D protected | H original | H protected |
|---|---:|---:|---:|---:|---:|---:|
| A1 Glycolysis | .089881 | .089881 | .026176 | .026176 | .026176 | .026176 |
| A2 Inhibitory reaction | .048924 | .066768 | .031229 | .031229 | .031229 | .031229 |
| A3 Josephson junction | .323532 | .327746 | .000096 | .000096 | .005296 | .005296 |
| A4 Respiration | .227513 | .227513 | .214370 | .214370 | .227513 | .227513 |
| A5 Schnakenberg reaction | .003379 | .003379 | .000678 | .000678 | .000678 | .000678 |
| A6 Laser | .014081 | .014081 | .000454 | .000454 | 2.79 × 10⁻¹⁶ | 2.79 × 10⁻¹⁶ |
| A7 Binocular rivalry | .068080 | .173399 | .025453 | .070343 | .069550 | .652623 |
| A8 Epidemic | .766569 | .763585 | .912303 | .912303 | .022462 | .912303 |
| Chemotaxis | .903471 | .903471 | .973302 | 1.17385 | .973302 | .984319 |

We divide each target's post-start squared errors by its variance on that assignment's fitting data. We average equally over time, targets, events and finally systems. For H the split means moved from .208625 to .365325 and from .092754 to .265816. The increase remains positive when dropping any single system, ranging from .07426 to .18549. Giving equal weight to seven groups by combining A1 with A5 and A2 with A4 yields .173344 to .385334. These are sensitivity checks, with no claim that the systems are independent random draws.

**Where the hybrid lost accuracy.** A8 accounted for 60.0% of the mean increase and A7 for 39.3%. Across all events, 75.3% of the increase came from requests that both policies served with their selected equations. The rest was the net result of three additional persistence forecasts on A8 and one avoided persistence forecast on chemotaxis. Even on the 13 A8 events with both equations available, H rose from .02042 to .61386.

**Two controls.** The earlier reading changed 2 of 81 choices. Its omitted means were .269314, .242673 and .150690 for F, D and H. The near-tie selector changed just one full choice and no half choices. It recovered both direct inhibitory signs on A7 in H, but left reinforcing memory loops. It withheld scientific approval for A8 in all three H assignments because every near-tied choice had a forbidden bypass. That preserves the accurate numerical reference without endorsing the proposed mechanism.

## Why the incubation check failed

The public text required that transmission enter the infectious population **“only after an incubation stage”**, with transmission declining as susceptible individuals are depleted. The formal requirement supplied to the previous search was a delayed path. Two of three earlier Qwen readings quoted the timing condition and encoded only the existence of a hidden path. The subsequent audit recorded a bypass. That finding had no power to change the selected equation.

For the original full H fit, writing the hidden coordinate in units that expose its balance gives

\[
J=0.440575\,uIS,\qquad
\dot S=-J-0.00024607\,S,\qquad
\dot I=J-0.164397\,I .
\]

Here \(u\) is the contact signal and \(I\) the measured infectious fraction. There is an indirect route \(u\rightarrow S\rightarrow I\). Its sign is negative because greater contact depletes the stock. The **positive** contribution to the infectious rate is immediate, since \(\partial\dot I/\partial u=0.440575\,IS\) when other quantities are fixed. The rate can change immediately even though \(I\) itself is continuous. The name Qwen gave the hidden state did not determine its role.

When the interpreted requirement specifies exclusive mediation, the new check looks for a route through hidden dynamics and tests reachability again after deleting the hidden states. If an active route remains, it vetoes the fit. An inactive declared bypass leaves uncertainty. This works even for a bypass through another observed variable. An ordinary request for a mediated effect allows parallel routes. This distinction applies to any supported graph.

All three new readings of this item requested exclusivity. Seven of 15 eligible H full fits had an active bypass, including the original winner. The other eight satisfied that particular graph test. None of the 15 verified the separate resource-dependent production check. The selected replacement, `r29`, in its normalized coordinates is

\[
J=1.32711\,\frac{y}{4.52488+|y|}\,z,\qquad
y'=0.000251057-0.845372\,y+J,\qquad
z'=0.775856\,v-0.148595\,z-J .
\]

Here \(y=I/0.11217815\), \(v=u/1.5\), the clock is elapsed time divided by 2.5, and \(z(0)=4.41023\). The new input now passes through \(z\). If \(z\) were the incubating stock, its contact-dependent inflow would be independent of susceptible depletion. If \(z\) were susceptible stock, its loss \(J\) would enter the measured rate immediately. The automatic result is unresolved on depletion. Orion judged the full mechanism contradicted in the submitted balances. Neither interpretation establishes a satisfactory model. Training NMSE went from .01094 to .87600. The nine H patterns retained for this fit include both explanations.

This example exposes a general distinction between **an input reaching an output through some state** and **the specified process connecting the right balances through the required stage**. A graph cut tests the former and rules out a class of shortcuts. It cannot name a hidden coordinate, impose an exact waiting time or establish that the same flow does both jobs.

## Two more lessons from the equations

### Rivalry can have the right signs and almost no effect

D changed a reinforcing loop to a weakening loop on the right, preserving the inhibitory interaction in both directions. In the replacement each percept \(y_i\) increases a transfer \(J_i=g_i\phi_i(y_i)z_i\) from its supporting stock. That depletes \(z_i\), reducing subsequent facilitation of the same percept. Both halves recovered the same qualitative pattern.

H replaced stimulus-driven filters with two perception-driven memories proposed by Qwen. Both cross effects became inhibitory. To test their size, change one initial percept and keep the other percept and both stimulus histories identical. Divide the first change in the receiving percept by the imposed start difference and the sampling interval.

| Initial value changed | Observed | Original H | Protected H | Protected D |
|---|---:|---:|---:|---:|
| Left, measuring right | −.196684 | −.866473 | −.000001611 | −.413027 |
| Right, measuring left | −.198173 | +.107440 | −.000001909 | −.308047 |

The literal directional interpretation gives H credit for the signs. The response is about five orders of magnitude too small. Its full fitting error rose from .04554 to .57995. For D it rose from .02236 to .04389. In the viewer, use the full A7 fit and expand the paired comparison. The first two comparisons change one initial percept at a time.

The automated reading of “mutual inhibition between the two percepts” also demanded a separate hidden route from each **stimulus** to the opposite percept. The text does not establish that extra condition. It explains how H could match both required inhibitory signs and still receive a conflict label. Three seeds agreeing on a citation cannot ensure that their inference follows from it.

### Negative feedback does not establish adaptation

The public request is for activity to move back toward its previous level while the input is still changed. The protected full D and H fits share a negative loop. The original and the replacement each showed an excursion in the observed direction followed by some return on only 4 of 12 informative changes. The latter had one fewer structural conflict, so it won despite the remaining behavioral conflict.

Orion independently reduced the fitted linear response to a two-pole transfer. The impulse response is proportional to \(e^{-0.006955t}-e^{-0.023455t}\) with a positive multiplier. It stays positive for positive time. A sustained monotone increase, measured relative to the unchanged control, therefore cannot produce an excursion followed by return in this realization. Apparent movement on a single absolute curve can come from drift already present in the control. The new equation moved from unresolved to contradicted under the independent reading.

## What selection can accomplish

The original selector already chose a fit passing every extracted check in **42 of the 43 pools** that contained one. Across all 81 pools, protection changed 19 choices. All 19 were outside the original error band. The one additional automatic pass was a half-fit of D on chemotaxis, with limited recovery. On the other 38 pools, no ranking of these candidates could pass every extracted check.

| Evidence available in a pool | Pools | Meaning |
|---|---:|---|
| All checks passed together | 43 | At least one candidate had a witness for every extracted check. |
| One check had no supporting candidate | 26 | The missing witness may reflect uncertainty, a limited representation or a real conflict. |
| Checks possible separately but impossible together in the pool | 12 | An inclusion-minimal subset has no common supporting fit. The report identifies one candidate per removed condition to verify minimality. |

Allowing unresolved claims while still excluding conflicts increases the number of pools with an option from 43 to 49. This is a statement about the saved candidates and chosen tests. It cannot rule out an equation outside the pool.

**Interpretation remains a separate bottleneck.** Of the 43 protected choices that passed the automatic tests, Orion assessed 25 as representing all public mechanisms and 18 as unresolved. Five of the 38 remaining choices represented the requested mechanisms under the independent reading. For example, on respiration all three input readings agreed on a direct nutrient-supply effect based on the channel description. The oxygen-dependent shared consumption requirement was absent from the consensus. This is why the viewer shows the public text alongside both assessments.

**Recommended policy for the next study.** Retain the original forecast for prediction when no scientifically adequate, comparably accurate alternative exists. Clearly label contradicted predictions as numerical references. Keep competing scientifically motivated equations with their remaining uncertainties. For an explicit process constraint, give the constructor the missing process and balance relationships before allocating fitting slots. Test response magnitude on matched fitting events alongside path signs. This is a proposed next experiment. The frozen pipeline and its earlier evaluations have not changed.

## Verification and replay

Orion separately verified every one of the 3,456 event forecasts and 3,840 target-event scores. The largest absolute difference across 9,576 numerical comparisons was \(1.34\times10^{-15}\) or less. Independent integration on 680 fitting schedules covered each of the 63 selected nonparent fits. On 328 distinct omitted deployments for those nonparent choices, 321 used their ODE successfully and seven had a confirmed domain failure. This count removes repeated choices across selectors, unlike the per-policy denominators above. The largest pointwise discrepancy on those 321 was below \(5.4\times10^{-6}\) fitting standard deviations.

The study drew on the earlier public results. Its small candidate grammar supports one or two targets and up to two new hidden coordinates. Reading prompts define general categories of constraints. Procedure and budget were identical for all nine systems. The reviewer used system-specific text only for evaluation. This establishes reproducibility on a familiar panel. Transfer to genuinely new scientific language and systems needs a separate test.

The plan and public prompts are at `99b9b5ee`, candidate assessment and rollout at `2cf58d81`, scoring at `02f5ac66`, supporting diagnostics at `016aa818` and the independent viewer at `d0bb1cd2`. All observations used here belong to the public training split. The complete decisions were locked before forecasting and all forecasts were locked before scoring. Reversing order reproduced the forecast digest. Resuming with cached replies reproduced the same decisions, forecasts, scores, six CSV files and HTML.

Run from the project root with the existing local artifacts. No new provider requests are issued. The optional `--review` flag with its two arguments adds Orion's evaluation after scoring. Its chain must identify the exact selections and forecasts. The table contains AI-agent interpretations. It does not constitute a human scientific review.

~~~bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pilot=output/orion-expansion-pilot-20261226
replay=output/orion-route-replay-20261226
prior=output/feedback-paths-20261226
study=output/hypothesis-selection-20261226
plan=8ed49a3240659de8e4dfdc941db82f9ed4c27278209ae9cefb22eadcfc2e7a6b
reading=df7e6611b423e0a8925defb5a7f68102f4c29e7280c269cff1da1504935157d9
selected=6d4393deda7c05e8bba3ea1bfc1780f46365b2385ae4cde0bcaf62ace887e9ff
issued=d5eefc0886806644396b67b3e3bc9cd2f6101a2550eadd523589cbc376672704
scored=224b18a219db6f49f56c50e0206495e48d86ff11f27469df917d36c5e5deb015
review=f44fbcf2e08424d291a3642d1529e8696fca8b0f7b1b18ab0f9b4d59b660ab2e
auditor=output/orion-selection-review-20261226/verified/$issued
python -m scripts.hypothesis_selection.campaign "$pilot" "$study" --collect "$plan"
python -m scripts.hypothesis_selection.selection "$pilot" "$replay" "$prior" "$study" "$reading" --verify
python -m scripts.hypothesis_selection.release "$pilot" "$replay" "$prior" "$study" "$selected" --workers 3 --verify
python -m scripts.hypothesis_selection.scoring "$pilot" "$replay" "$prior" "$study" \
  "$selected" "$issued" --groups '{"A5":"A1","A4":"A2"}'
python -m scripts.hypothesis_selection.exhibit "$pilot" "$replay" "$prior" "$study" \
  "$scored" --review "$auditor" "$review"
~~~

Open `REPORT.html` in the study folder. The top table initially shows omitted events. The equation panel opens on the full-fit bypass case. Click a row or choose a fitting assignment to inspect a particular decision. Under the curves, select a matched pair to compare differences for the same fitted system. For the earlier graph choices and cost accounting, see the [previous comparison](PHASE_C_FEEDBACK_PATHS_RESULTS.md).
