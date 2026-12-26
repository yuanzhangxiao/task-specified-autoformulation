# Joint construction and separate scientific assessment

26 December 2026 · [Registered design](PHASE_C_JOINT_CONSTRUCTION_PLAN.md) · [Numerical control](PHASE_C_JOINT_FITTING_PLAN.md) · [Replay](PHASE_C_JOINT_CONSTRUCTION_REPLAY.md)

**Building several requirements into one candidate before fitting improved both the availability of scientifically credible equations and average forecast accuracy.** At the same 20 attempted fits per system, mean validation NMSE fell from 0.09060 to 0.08184. The number of primary equations passing the automatic checks with complete citation coverage rose from four to seven of nine. A separate AI review found the requested mechanisms represented in six of those seven. This is a development result on familiar, clean systems. The test and private evaluation sets remain sealed.

## What the earlier numbers meant

The [prior experiment](PHASE_C_HYPOTHESIS_SELECTION_RESULTS.md) compared two ways of selecting a model from identical fitted candidates. A conflict belongs to a **candidate and a requirement**. For instance, a direct positive term in the output rate conflicts with a requirement that every input effect pass through an intermediate state. The requirements themselves can be perfectly compatible. An unresolved check means the available evidence establishes neither compliance nor contradiction. For example, a written equation might admit a shared process through algebraic refactorization, while the checker only recognizes an explicit shared flow.

The old selector avoided a prohibited bypass whenever possible, minimized the number of contradicted clauses, then minimized the number of undecided clauses. If every option fell short, it could prefer an incomplete fit with fewer negative findings, even at much greater prediction error. It still issued a numerical forecast.

* **81 pools** came from nine systems, three methods and three training assignments per method. A pool is the set of eligible fitted candidates for one decision. Forty-three pools contained a pass under the earlier checks. The numerical selector chose a pass in 42. The protected selector chose one in all 43. No pass was lost. In 18 more pools the selected candidate changed although neither choice passed. The other 20 incomplete choices stayed the same.
* **144 earlier hybrid forecasts** used only the hybrid method and the two half-training assignments. Each half fit predicted the eight other training trajectories. The number 18 also occurs here because nine systems times two halves is 18. This is a different set from the 18 incomplete switches above.

| Earlier hybrid choice | Half fits | Forecasts | Original NMSE | Protected NMSE |
|---|---:|---:|---:|---:|
| Passed both times, unchanged | 10 | 80 | 0.057119 | 0.057119 |
| Incomplete, unchanged | 4 | 32 | 0.394056 | 0.394056 |
| Incomplete, changed | 4 | 32 | 0.141249 | 0.883215 |
| All | 18 | 144 | 0.150690 | 0.315571 |

The four switches occurred in one half of rivalry, both halves of the epidemic and one half of chemotaxis. They account for the entire **increase** in the mean, since (32/144) × (0.883215 − 0.141249) = 0.164881 up to rounding. These are operational errors, including fallbacks. The other 112 forecasts also had errors. Scoring every request prevents either method from improving its headline score simply by declining more difficult requests. Scientific endorsement is a separate output.

## What changed

For each system we reused the same public task, cached Qwen3.8-27B interpretations and graph sketches, common parent and all 16 training events. No new LLM responses, simulator equations or external reviews entered construction. The grammar allows up to two new hidden coordinates and 12 signed processes. Observed states can feed other rates, including their own drivers. Each search attempts ten graphs with two starts apiece. We charged failed starts to the budget and held the incumbent available to both searches.

1. **Construct the graph for all obligations together.** Translate the interpreted clauses to signed paths, exclusive routes, shared flows, feedback and response requirements. Generate graphs by composing these operations and by editing or retaining proposed sketches. A single rate can enter two balance equations with opposite signs. A graph without a missing structural check takes priority over graphs with gaps. Diversity among the remaining families and a direction estimate from isolated changes are search heuristics.
2. **Eliminate impossible exact matches where justified.** For a one-sided rate, projecting the post-start observations onto the corresponding monotone sequences with the observed start fixed gives a lower bound on squared rollout loss. For one output, identical forcing and shared hidden starts, absence of a feedback path from that output through hidden dynamics back to it makes the relevant hidden drivers identical. Under uniqueness the two scalar trajectories cannot cross. Observed reversal excludes an exact fit in that class. Both exclusions require clean observations and the stated domain and initialization assumptions. An excluded class may still approximate the data well.
3. **Fit and recheck.** A possible path can acquire zero strength, the wrong sign or cancellation after fitting. Behavioral checks require actual rollouts. Every fit has at most 36 sensitivity evaluations plus separate audits. As an additional comparison, Orion continued each fit and tried another start on exactly the same graph, with at most 72 extra evaluations in total. Reapply the same numerical and scientific checks and keep both the original and any improved endpoint.
4. **Return a forecast and a separate assessment.** Let L be the smallest eligible training NMSE. Apply the existing simplicity preference within L + max(0.0001, 0.05 L). Prefer a passing choice inside this band. When no such choice exists, retain the numerical reference. Offer a passing alternative separately if one exists. Otherwise withhold complete scientific support and expose the individual findings. Count a model as supported only when every extracted test passes and every public requirement bullet has a citation. Citation coverage is necessary here and can still miss part of a sentence.
5. **Lock the decisions before creating validation requests.** Evaluate each policy on the same four public development validation trajectories per system in release v2.2. Only time, inputs and permitted initial measurements reach the forecaster. Produce every prediction before generating validation outcomes. There are 600 scored post-start samples per trajectory, with no resets. Average squared errors divided by the respective target's full training variance over time, targets, events and systems with equal weights at each level.

The new preference never moved the primary away from the numerical reference across the 54 paired training decisions (nine systems, three pools, two effort levels). This run measures gains from changing the available candidates and their fits. It gives no positive estimate of the effect of breaking a close tie in favor of scientific support.

## Matched and expanded budgets

H is the previous hybrid. J uses joint construction. The protected row applies the earlier ranking to H using the same fitted equations. H + J pools both searches. A refit adds the same extra budget per attempted fit. All rows had 36 primary forecasts and zero fallback forecasts.

| Search and selection | Slots per system | Training mean | Validation mean | Median system | Pass with citations | Separate review represented |
|---|---:|---:|---:|---:|---:|---:|
| H | 20 | 0.106220 | 0.090600 | 0.009537 | 4/9 | 4/9 |
| H, old protected selector | 20 | 0.284179 | 0.237338 | 0.010521 | 4/9 | 5/9 |
| J | 20 | 0.092915 | 0.081842 | 0.002334 | 7/9 | 6/9 |
| H, refit | 20 + refit | 0.102427 | 0.087867 | 0.009537 | 4/9 | 4/9 |
| J, refit | 20 + refit | 0.080855 | 0.071405 | 0.002334 | 7/9 | 6/9 |
| H + J | 40 | 0.086261 | 0.077197 | 0.001823 | 7/9 | 6/9 |
| H + J, refit | 40 + refit | 0.074843 | 0.066437 | 0.001823 | 7/9 | 6/9 |

The matched reduction was **9.7%** at the original effort, and **18.7%** when both searches received additional optimization. At the original effort it remains positive when any one system is removed from the mean after scoring, from 0.00331 to 0.01508. This sensitivity calculation involves no refitting. The combined result improves on H by **26.7%** at higher cost. These systems informed development, so none of these differences estimates performance on an independent random sample of systems.

| Validation group under the common automatic rule | Systems | Requests | H | J | H + J, refit |
|---|---|---:|---:|---:|---:|
| Pass throughout | A1, A2, A5, A6 | 16 | 0.003086 | 0.013550 | 0.003097 |
| Newly passing | A3, A7, A8 | 12 | 0.022145 | 0.000806 | 0.000778 |
| Still incomplete | A4, chemotaxis | 8 | 0.368309 | 0.339981 | 0.291605 |

The matched revision did worse on the four previously passing systems. Most of this loss came from A1. The pooled search retained H's better graph there using training data alone. Improvements in forecast accuracy on the last row provide no evidence that the respective mechanisms are correct.

| System | H | H protected | J | J refit | H + J refit | Combined automatic / review |
|---|---:|---:|---:|---:|---:|---|
| A1 Glycolysis | .001823 | .001823 | .043635 | .046533 | .001823 | pass / represented |
| A2 Inhibitory reaction | .010521 | .010521 | .010566 | .010566 | .010566 | pass / represented |
| A3 Josephson junction | .002190 | .002190 | 3.36e−5 | 7.29e−9 | 7.29e−9 | pass / unresolved |
| A4 Respiration | .184228 | .184228 | .163822 | .158073 | .158073 | citation gap / contradicted |
| A5 Open trimolecular reaction | 1.77e−15 | 1.77e−15 | 1.77e−15 | 1.77e−15 | 1.77e−15 | pass / represented |
| A6 Pumped laser | 3.46e−16 | 3.46e−16 | 3.46e−16 | 3.46e−16 | 3.46e−16 | pass / represented |
| A7 Binocular rivalry | .054706 | .703798 | .002334 | .002334 | .002334 | pass / represented |
| A8 Epidemic | .009537 | .601525 | 5.10e−5 | 3.77e−18 | 3.77e−18 | pass / represented |
| Chemotaxis | .552391 | .631953 | .516140 | .425138 | .425138 | conflict / unresolved |

## Where a revision is needed

### Candidate generation, optimization and interpretation leave different evidence

Of 2,031 emitted J proposals, 435 were repeated, seven were invalid and 159 failed a necessary condition for exact reproduction. Of the 1,430 remaining proposals, 759 had possible graph evidence for every structural clause. Selection before fitting advanced ten per task, for 90 graphs in all. Of these, 77 came from the algorithm, six from Qwen sketches and seven from algorithmic edits to Qwen sketches. All used the same public interpretations. Eight of the nine primary J equations came from algorithmic composition. On the laser task J chose a deterministic revision of a Qwen sketch.

| Stage, excluding inherited parents | H | J |
|---|---:|---:|
| Distinct offered graphs by system | 90 | 90 |
| Required structural evidence possible | 34 | 90 |
| Above and no exact-data exclusion | 17 | 90 |
| At least one original fit passes extracted checklist | 30 | 74 |
| Above and survives both pre-fit screens | 16 | 74 |
| At least one fit passes after keeping both endpoints | 30 | 76 |
| Numerically eligible starts before extra fitting | 165/180 | 165/180 |
| Numerically eligible starts with extra fitting | 174/180 | 176/180 |
| Checklist passes by start, first fit | 58/180 | 134/180 |
| Checklist passes by start, refitted endpoint | 60/180 | 131/180 |
| Checklist passes by start, either endpoint | 60/180 | 143/180 |

The H screens here are retrospective. Each graph has two starts. The checklist figures include partial interpretations, in particular the extracted respiration clauses. The rows are different tests. Fourteen H graphs passed the extracted checklist yet could not match every clean trajectory exactly under the assumptions. The old experiment never eliminated those graphs. Refitting lost an earlier pass on 12 joint starts across eight graphs. Seven of the eight would have lost every passing fit if we had discarded the original endpoints.

There were 348 distinct graph/start computations because 12 slots coincide between arms. Additional fitting made 20 of 30 previously ineligible starts eligible. Of 318 originally eligible distinct starts, 119 reduced training NMSE by at least 10%. This is positive evidence of optimization headroom on those fixed equations. A failed restart alone cannot establish structural impossibility. Original sensitivity counts were 6,278 for H and 6,230 for J. Extra evaluations numbered 10,021 and 9,855 respectively, charging each arm its own slots, with separate endpoint integrations. Construction and LLM costs are outside the sensitivity budget.

**Before fitting**, the earlier H offers on A3, A7 and A8 each had zero of ten graphs with all required structural evidence. **After extra fitting**, all three H pools still lacked a complete pass. J initially delivered six, eight and ten distinct passing graphs respectively. In contrast, J had ten structurally plausible chemotaxis graphs but only one passed after initial fitting, increasing to two with retention and recovery. The evidence distinguishes missing graph opportunities from an unresolved behavior or fitting issue. It does not certify the best possible fit in each family.

### A8 illustrates the difference

The original full-fit hybrid gave a positive contact-dependent term directly to the infectious rate. A hidden path existed, but the direct route bypassed incubation. The older protected choice used an intermediate state while leaving depletion unresolved. Seven of the 15 eligible H choices, including the incumbent in the denominator, had an active bypass. None verified that the same input-dependent rate depleted an upstream stock and supplied downstream production. Even allowing the refit did not produce a fully supported H option.

The joint constructor can allocate one rate to a loss and a gain, and route only the intermediate outflow to the measured state. One J graph (slot j03) had validation NMSE 0.00005103. Continuing the fit and allowing the registered restart on this graph produced j03+ at the numerical error floor. Expressing both hidden coordinates in the units of the measured fraction by multiplying by the training scale 0.1121781474, and restoring the original clock and contact level, gives

\[
v = 0.45 u I S,\qquad
\dot S = -v,\qquad
\dot E = v - 0.47 E,\qquad
\dot I = 0.47 E - 0.30 I .
\]

Coefficients are rounded. The fitted shared initial values are approximately S(0) = 0.995 and E(0) = 0.002. I starts from each permitted measurement. S and E admit a susceptible and incubating interpretation. Summing the balances gives the rate of loss of the three-state total as 0.30 I. At fixed states, changing the contact level u changes the rate into E, while the instantaneous rate of I remains unchanged. This is one compatible explanation on the available observations.

The old 0.009537 versus 0.601525 gap persisted on validation after fitting all 16 events. The better joint graph demonstrates that the earlier deterioration did not require a false specification or missing training events. It gives no guarantee of finding such a graph for every system.

### Three remaining scientific questions

* **Junction.** The measured dynamics are predicted very well. A small leak and direct drive into the proposed phase coordinate leave the physical interpretation undecided. This is one automatic pass that the separate reading left unresolved.
* **Respiration.** The extracted checklist missed a public oxygen requirement. Its omission explains the reduction from five H raw passes to four with citations, and from eight to seven for the combined primary. The selected balance lacks an oxygen-dependent sink in the proposed oxygen equation. The missing citation blocks automatic endorsement. A complete extraction should precede further optimization here.
* **Chemotaxis.** The combined predictor passed 10 of 12 informative return checks. Its separate scientific alternative passed 12 of 12, at validation NMSE 0.558918 versus 0.425138. Orion used a different question, comparing step responses to matched no-step drift on 15 training contrasts. For that alternative, four of the 15 relative responses failed to recover. An earlier retained equation, j08, met both readings but predicted less accurately. No deployment choice was changed by that retrospective comparison.

With that separately returned alternative, eight systems have an automatic pass with complete citations. Across **the same eight systems**, the numerical recommendations average 0.054983 and the automatic scientific choices 0.071705. The two policies differ only on chemotaxis. The separate review of the nine primary equations classified six as represented, two unresolved and one contradicted. Orion evaluated 48 issued equations and fitted versions without the current selection labels or validation scores. Orion knew the previous pilot and aggregate fitting outcomes. This is an AI assessment under a fixed rubric. It still needs domain-expert review.

## Limits and transferable checks

The generator uses mathematical operations, signed paths and public role identifiers. A replay after masking all channel names, units and public prose **after interpretation** regenerated all 180 J slots and starts identically. This says nothing about robustness to a different interpretation of the public prose. The requirements parser expects the registered public format. The search has bounded graph size, an explicit library of operators, hand-designed composition rules, and heuristic priorities, including special treatment for the general requirement of adaptation. The study runner fixes the number of tasks and trajectories for this comparison.

Training-only removal controls reran nominations, keeping the scoring criteria fixed. Without the extra extracted clauses, 52 of 90 choices survived both screens. Without the clean-data exclusions, 79 did. Without Qwen graph sketches, 90 did, with 78 structures unchanged. The last control still used the interpretations. These counts estimate availability before fitting. They cannot isolate the effect of the LLM or the screens on validation error.

The second integrator reconstructed every combined primary prediction using scalar equations and DOP853, with maximum difference below 6.77e−7 training standard deviations. Reversing request processing and scoring order reproduced the original records. Independent scalar arithmetic agreed on all 736 event scores across policies and controls. There were only 36 distinct validation events. All validation starts and command levels lay within the corresponding training ranges. Exact matches on clean trajectories do not establish robustness to noise, unique physiology, or generalization beyond this development panel.
