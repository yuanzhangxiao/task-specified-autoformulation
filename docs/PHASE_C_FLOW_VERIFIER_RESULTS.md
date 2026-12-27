# What the extended mechanism verifier changed

27 December 2026 · Expansion v2.3 · Fixed candidates · Public training data only

The stronger verifier changed which claims we can support. It left the primary forecasts unchanged. In the nine original pools, at least one candidate per pool passed all executable tests. Eight forecast choices passed those tests themselves. Only **two pools** had both a fully expressed specification and a supported model. A good prediction alone cannot fill a missing piece of scientific evidence.

See the [language and algorithm](PHASE_C_FLOW_VERIFIER_LANGUAGE.md), [initial plan](PHASE_C_FLOW_VERIFIER_PLAN.md), [earlier results](PHASE_C_INDEPENDENT_VERIFIER_RESULTS.md) and [table guide](../scripts/flow_verifier/tables.md). The local review is in `output/flow-verifier-20261227/REPORT.html`. It includes the original equations, per-model findings, alternative fits, control experiments and switchable trajectory plots. The companion `evidence.zip` contains that report, 15 CSV files, a summary, guide and checksums.

## Reading and evaluation

Orion supplied a separate reading of 29 public mechanism statements in 26 distinct texts before scoring. This is a second AI interpretation by a collaborator familiar with the project. It is not independent experimental ground truth. Each statement cites source text and identifies any untested remainder. The previous formal graph obligations stayed in force. The new reading has 35 binding predicate applications. Six bind a measured participant, 17 allow an internal participant and 12 need no intermediate.

The language can now bind the same participant across a process, test exclusivity of a particular flow, and characterize sampled response size, timing and recovery with explicit measurement uncertainty. Five previously incomplete texts became expressible. One previously considered complete had an unexpressed removal requirement. Overall coverage rose from **9/26 to 13/26**. These percentages describe the reading. They do not measure model accuracy.

We reused the [earlier data and eligibility rules](PHASE_C_INDEPENDENT_VERIFIER_PLAN.md). No model generation, refitting, budget change, validation or test event entered this comparison. A fit is a parameter vector. Several starts can share the same structure.

| Comparison | Pools | Audited fits | Selectable fits | At least one pass on executable tests | Complete readings | At least one fully supported model |
|---|---:|---:|---:|---:|---:|---:|
| Original, multiple construction methods | 9 | 873 | 760 | 9 | 2 | 2 |
| Separate, smaller development library | 136 | 2,534 | 2,534 | 84 | 44 | 20 |
| Supplement with more connections to measured states | 9 | 155 | 155 | 4 | 5 | 2 |

The panels share systems and some observations. Keep the denominators separate. The development grid contains 37 noiseless conditions at the original cadence, 18 sparse conditions, and 81 noisy conditions. It reuses fitted probes from ten model templates and two starts. The grid tests the assessment protocol with different fits and acquisitions. The supplementary models were never added to either other panel.

## The original nine pools

All **873/873** admitted vectors satisfied the original active graph requirements. After adding the scientific tests, 318 passed all executable tests, 470 had at least one unresolved test without conflict and 85 conflicted. In the 760 selection slots the corresponding counts were 296, 385 and 79. A candidate with a conflict and an open test counts once as conflicting. The loss is whole-event training NMSE on measured outputs. Tiny errors can reflect a favorable mathematical family. They provide no evidence of uniqueness.

| System | Forecast model | NMSE | Passing executable checks / slots | What remains for the full statement |
|---|---|---:|---:|---|
| Glycolysis | `r29+` | 0.002570 | 70/80 | Identity of the internal pool |
| Iodide reaction | `extend-00-1` | 9.19e−17 | 31/96 | Specific intermediate and removal versus inhibited production |
| Josephson junction | `extend-04-0` | 2.50e−17 | 12/94 | Physical meaning of the accumulator and opposing action |
| Respiration | `extend-00-1` | 0.040281 | 16/92 | Material represented by the second stock |
| Trimolecular reaction | `j15` | 2.72e−15 | 70/97 | Identity of the evolving pool |
| Pumped laser | `j18` | 3.65e−16 | 30/71 | Meaning of the internal state and amplification versus additive production |
| Binocular rivalry | `j16+` | 0.001929 | 35/69 | Forecast endorsed for the supplied reading |
| Incubation | `j03+` | 3.42e−18 | 31/66 | Physical interpretation of the stock, flow and intermediate |
| Chemotaxis | `extend-05-0` | 0.047930 | 1/95 | A different fit, `extend-08-1`, is endorsed at 0.297187 |

### Why the exclusivity question changed

The earlier rule could prohibit **any** bypass by an input. Here a particular production process must be mediated, while a separate input effect on clearance can be allowed. A sign pattern alone can also describe reduced removal. The [transfer audit](PHASE_C_FLOW_PROCESS_AUDIT.md) checks connected, donor-consuming rates explicitly. The [domain extension](PHASE_C_FLOW_DOMAINS.md) certifies five additional cases starting at zero by checking derivatives on the relevant boundaries.

In the original incubation pool, the older whole-input test passed 56 of 70 admitted fits. Of these, 35 showed a linked and active production route. The other 21 left the material route open. All 14 earlier whole-input conflicts also remained open for the narrower question. Four of the 35 positives were outside the original comparison slots, leaving 31/66. None of the 192 admitted probes in this system's separate development conditions established a transfer. An unresolved process need not be a direct bypass.

### Why a plausible adaptation remained open

The chemotaxis forecast reproduced the direction and return in all 12 informative steps. The hidden-state intervention supplied a sufficiently stable witness for 11. For `train_11` against `train_05` the relative discrepancy after refining integration was $1.64\times10^{-5}$, above the registered $10^{-5}$ threshold. A numerical uncertainty in the intervention blocked certification of the fitted mechanism.

The separate [solver sensitivity check](PHASE_C_FLOW_SENSITIVITY.md) compared finer RK4 and adaptive DOP853. Their worst relative difference for the disputed comparison was $7.12\times10^{-10}$. Both found an opposing contribution of about 0.280 against a comparison tolerance of 0.0000655. With this refinement the forecast would pass on 12/12 steps. We kept the original verdict and the follow-up separate. The result motivates a predeclared refinement rule when the effect itself is large relative to numerical uncertainty.

## Why two selection orders agree so often

Suppose interpretation is complete. Let $c_i$ count binding conflicts and $u_i$ count unresolved binding tests. Strict endorsement is available exactly on $S=\{i:c_i=u_i=0\}$. Removing conflicts and minimizing $u_i$ gives **exactly the same best tier whenever $S$ is nonempty**. If $S$ is empty, the second rule can offer a provisional hypothesis if at least one conflict-free candidate remains. Neither policy endorses it.

The prediction procedure prefers support within the global training-loss band. For a nonempty set $T$ the band ends at $m_T+\max(10^{-4},0.05m_T)$, where $m_T=\min_{i\in T}L_i$. Within a band prefer an existing parent, then lower complexity, lower loss and stable identifier. If no supported candidate is in the global band, keep the numerical prediction with its limitations labeled and show a supported alternative separately if available. Computing the band inside the best scientific tier can yield another winner. The earlier study gives a [numerical counterexample](PHASE_C_INDEPENDENT_VERIFIER_RESULTS.md).

Both rules chose the same supported models in every pool that had one. Compared with the previous assessment all 154 primary choices were unchanged. That does **not** imply that forcing forecasts to meet the scientific ranking would be free.

* In the original pools the forced change would affect chemotaxis only. Its training NMSE would increase from 0.047930 to 0.297187.
* In the development panel 12 of 20 endorsed models were in the global band. The remaining eight were outside. Forcing their selection would change six binocular-rivalry and two respiration predictions. Their mean training NMSE would rise from **0.058715 to 0.121348**. None of the 21 provisional leads would change a forecast. Counting all 41 conditions with a lead, the corresponding means were 0.293264 and 0.305485.
* Any drop in endorsement after reassessment concerns the scientific interpretation of fixed fitted objects. The comparison cannot attribute a change to fitting, and the losses are in-sample.

## What the development panel exposed

| Full decision | Earlier reading | Extended reading |
|---|---:|---:|
| Supported model available | 24 | 20 |
| Provisional only | 10 | 21 |
| All available fits conflict | 5 | 3 |
| Incomplete reading | 97 | 92 |

Seven conditions gained coverage and two lost it. Two former positives for adaptation lacked evidence of a common state carrying the return. Two further positives counted inhibition as removal, so the new reading records a gap. The old and new formulations answer different questions in some cases. Taking their conjunction as a sensitivity analysis retained all 20 endorsements, with 16 provisional hypotheses, eight all-conflict pools and 92 gaps.

The 21 provisional leads had 22 open binding findings. Ten concerned attribution of the return, six uncertain observations or unmatched changes, two missing transfer identities, two lack of a common accumulating opponent and two uncertain weakening effects.

The [presentation follow-up](PHASE_C_FLOW_OBSERVABLE_CHECK.md) changed only the display of provisional hypotheses. The 16 provisional chemotaxis leads returned in the right direction on just 69/170 clearly measured steps. Their raw trajectories still had maximal departure at the end of each of the 101 misses. In 96 of those cases the difference from the control shrank, showing why both views matter. Requiring each clear return before presenting a provisional hypothesis left 11 replacements and withheld five leads. On those 11 matched conditions the replacements improved from 47/110 to 110/110 clear returns. Their median predicted-to-measured peak ratio fell from 25.0% to **10.3%** and their mean training NMSE rose from 0.680 to 0.875. A qualitative return can coexist with an inadequate magnitude. Keep forecasts available, show these discrepancies and reserve full endorsement for complete support.

## Measurement uncertainty

The public wording did not supply numerical peak, timing or recovery cutoffs. We exported the errors and uncertainty checks for 68,256 event-output records. None of these descriptive magnitudes became an extra selection requirement.

| Observation setting | Matched steps with a resolved measured return |
|---|---:|
| Noiseless, including reduced sampling | 84/84 |
| 1% noise | 36/36 |
| 5% noise | 30/36 |
| 10% noise | 20/36 |
| Total | 170/192 |

The two simultaneous 95% calculations used 864,000 noisy post-start levels and 75,492 prespecified contrasts, respectively. The Gaussian multipliers were 5.42526 and 4.97210. Their assumptions and the projection to possible peak times are in the [language description](PHASE_C_FLOW_VERIFIER_LANGUAGE.md). The 22 unclear observations are counted separately from candidate failures.

Under the [controlled measurement experiment](PHASE_C_FLOW_SENSITIVITY.md), pointwise 95% intervals excluded at least one true feature in 1,463 of 10,000 simulated panels of three traces. The simultaneous intervals excluded a true feature in 14 and remained open without exclusion in 231. They covered all sample levels in 95.42% of panels, close to the 95.12% exact value for this simulation. Feature sets are conservative under these assumptions. This is a coverage check on measurements.

## Checks and limits of transfer

* Orion supplied 38 controls with defined answers. The initial version matched 36. A deduction about disconnected participants and another about feedback that can only reinforce the input resolved the misses. The revised version matched 38/38 and 12/12 additional controls. These counts assess implementation on development controls. They are not a scientific accuracy estimate.
* Replacing public names after binding, reversing order and replaying the assessment reproduced all 154 pools. A separate check recomputed each binding and optional grade for the 163 distinct selected pool-model pairs from the public packets and typed fitted equations, without using previous scientific grades. All agreed. The one-task CLI also reproduced 19/19 individual grades in a smoke check spanning all nine original systems and was exercised separately on an invented driven oscillator.
* Earlier affirmative findings, the [extension to algebraic outputs](PHASE_C_FLOW_READOUT_ADDENDUM.md), [process corrections](PHASE_C_FLOW_PROCESS_AUDIT.md) and later sensitivity analyses remain distinguishable in the export. The additional tests were developed during this study. Named benchmark reporting is separate from the verifier's decisions.
* The rules are reusable within the typed model classes and supplied role language. The data do not establish physical meanings, the correctness of the second reader's interpretation or the behavior of an untested system. A sufficient certificate can miss a real mechanism. Selection results are conditional on the available fitted candidates and measurement assumptions.

## Reproduction

For new tasks use the [archive-free command](PHASE_C_FLOW_VERIFIER_LANGUAGE.md#applying-the-verifier-to-another-task). For this exact historical comparison use the pinned v2.3 development packets, earlier fits and readings under `output/`, including Orion's separate `orion-flow-language-20261227` and the initial historical `controls-first/index.json` from `b3051261`. The latter is solely for the first-attempt control tally. Generated packets, results and source readings are not committed to Git. The export includes the source fingerprints. The archive checks fail on changed inputs or methods.

The following commands resume the signed runs in the recorded environment. Each repeated stage recomputes and compares its receipt. The initial `run2` assessment and the readout extension are intermediate results. `audit` gives the final assessment. `precision` and `observable` are separate sensitivity analyses.

```bash
set -e
export PYTHONPATH=src:. PYTHONHASHSEED=0
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=output/flow-verifier-20261227
r=6798d429574621ba8f0ce17eb695da9c7aebc506d00fe6ade6e1c464ff387082
a=056a133583ed850fac6523b0c88a543bf896d81f8764d5615304f30e1eaeba4b
i=3aedfc03fd6713dc9c753b616a23fc9ae89c829f5ab1959498317b1ce48e6a15
replay_verification() {
    local stage="scripts.flow_verifier.$1"
    shift
    python -m "$stage" "$@"
    python -m "$stage" "$@" --verify
}
python -m scripts.flow_verifier.paired_controls output/orion-flow-language-20261227 "$d/paired"
replay_verification calibration "$d/calibration"
replay_verification run output "$d/run2" --workers 3
replay_verification supplement output "$d"
replay_verification precision output "$d" "$r"
replay_verification audit output "$d" --workers 3
replay_verification fresh output "$d" "$a" --workers 2
replay_verification observable "$d" "$a"
replay_verification display output "$d"
python -m scripts.flow_verifier.report output "$d" "$i" --smoke
(cd "$d" && shasum -a 256 -c SHA256SUMS && unzip -tq evidence.zip)
```
