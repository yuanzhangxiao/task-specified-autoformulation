# Benchmark expansion review for Claude Code · Revision 2

25 December 2026 · For the 22 November design draft · Incorporates Orion’s numerical audit, the three original reviews and the two follow-up records

**Please implement the nine named, canonical, partially observed systems first. Add known measurement noise to both the forecast robustness study and the separate scientific assessment study.** The key test is whether a method predicts a consequence that the task description left open. We need an independent check of that consequence even when its fitted graph satisfies every stated requirement.

The design below updates the [first review](PHASE_C_BENCHMARK_EXPANSION_REVIEW.md), including its answer to decision 7. These are recommendations for a separate release. Preserve the existing frozen data, prompts and evaluation results. Start with a training-only qualification report. Keep outcomes for later forecast evaluation inaccessible to model construction.

## 1. What the reviews require

| Priority | Concern in the reviews | What the benchmark should provide | What the paper should report |
|---|---|---|---|
| First | 7pHK and pp8W questioned breadth, related variants and easy tasks rich in auxiliary signals. | Distinct driven systems with a substantive reason for each. Include restricted observation, matched controls and a record of every channel permission. Document shared equation structures and sources. | Results for each system, a system-weighted average, and a sensitivity analysis that groups related families. Report the existing glucose variants together. |
| First | pp8W explicitly requested measurement noise, sparse sampling and changes to which states are observed. | A clean comparison, paired noise levels, two observation strides, and matched observation masks. Preserve the forcing clock. | Degradation relative to the same clean task, uncertainty over measurement draws, and signal strength. Separate measurement randomness from optimizer or proposer randomness. |
| First | Ewor and 7pHK asked what was discovered beyond the prompt and whether compliance is circular. Ewor repeated this point in follow-up. | A hidden evaluation key with intervention responses and a change of dynamics that matters on at least one permitted experiment. Include an underspecified version that leaves the tested consequence unstated. | Separate graph compliance, observable response prediction, hidden-state correspondence where justified, and exact law recovery. A correct response may come from a different internal mechanism. |
| First | pp8W and 7pHK asked whether the user's hypothesis can be incomplete, ambiguous or wrong. | Several readings of the same experiment, including a true and a false restriction. Vary whether the available measurements distinguish them. | True challenges, false challenges, unresolved decisions, posterior calibration and proposed revisions. Keep a count of designs where no comparison is possible. |
| Next | pp8W requested higher dimension, coupling, time scales and cost. 7pHK objected to a single privileged simulator draw. | A controlled scaling study with multiple independent draws, a fixed eligibility rule and public generation parameters after evaluation. Reuse the existing dimension and coupling controls. | Actual costs as dimension, coupling and time scales change. Extra draws from the same generator do not increase the number of domains. |
| Paper and comparison design | Ewor asked about latent capacity, seed stability, manual models and the evolution of a discovered model. 7pHK asked for stronger baselines and precise implementations. | Equal-information interfaces, a place for fitted hypotheses, and replayable model and budget records. | Capacity and specification ablations, trained baselines, per-seed structural and predictive variation, and one auditable revision trace. |

The original data-quality study already included a T2 noise and sampling sweep and CSTR sensor substitutions. Its corruption policy included other measured channels and starting measurements. Keep those results as historical controls. The new target-only plan isolates a different question. See [prior stress experiments](ICLR_2027_STRESS_STUDIES.md).

## 2. Count systems and conditions separately

| Stage | Added | Cumulative clean presentations | Comparison |
|---|---:|---:|---|
| Canonical, named, hard | 9 | 9 | Primary comparison across A1–A8 and chemotaxis |
| Canonical, named, easy | 9 | 18 | Additional observations under the same trajectories |
| Canonical, anonymous, hard | 9 | 27 | Sensitivity to the information removed by anonymization |
| Changed law, anonymous, hard | 9 | 36 | Law changes with names held out |
| Changed law, **named**, hard for chemotaxis only | 1 | 37 | Complete the two-by-two naming and law comparison for that system |

The arithmetic is $8\times4+1\times5=37$. There are nine underlying designs. Adding the last presentation for the other eight systems would give 45. Anonymization that removes both names and units tests both changes together. Reserve a pure-renaming control if claiming a name effect alone. Do not claim nine unrelated mathematical families without checking their shared structures.

**Budget.** Run deterministic methods once and verify replay. Use three fixed algorithm seeds on the clean grid for stochastic methods. For each additional observation condition use one common prespecified algorithm seed also present in the clean runs. A three-seed sensitivity subset can be added separately. A performance comparison across noise levels must use the same algorithm seeds. Do not select the best seed. The proposed grid below is an upper plan for methods that run all conditions.

| Additional forecast conditions on canonical named hard | Count | Cumulative including the clean grid |
|---|---:|---:|
| 5% measurement noise, three acquisition replicates per system | 27 | 64 |
| Clean target observations every second or fourth sample | 18 | 82 |
| 1% and 10% noise, same replicate counts | 54 | 136 |

There are 37 clean presentations plus 99 additional observation conditions. This gives 136 searches per deterministic method or $37\times3+99=210$ searches per stochastic method, before replay, optional controls or retries. Measure time per search before estimating compute needs. If costs bind, prioritize the nine primary cases, 5% noise and sparse measurements, then complete the axes. Keep the original six-system exploratory LLM-SR subset at one common seed for all methods compared on it. The packet's `RUN_GRID.csv` is a design sheet, with no simulator parameters, outcome data or private seeds.

## 3. How to add noise and missing measurements

**Forecast track.** Generate the clean training split once for each underlying system and law. Isolate each learner from other conditions. For target $k$ use independent centered Gaussian errors with known SD equal to 1%, 5% or 10% of that target's clean training population SD. The clean condition adds zero. Never estimate the SD from a fitted model's residuals. Keep inputs, auxiliaries, covariates, timestamps and calibrated initial values exact for this track. Publish the SD in channel units. Do not clip readings. Flag constant channels. Separate uncertain starts, input errors or temporal correlation into later studies that explicitly model them.

- Draw once per system, event, channel, noise level and replicate. All methods get identical acquisitions. Keep generation seeds and clean targets private during evaluation. Do not let a method combine replicates or transfer its fitted solution from the clean view.
- Score against clean independent trajectories with the same target scales computed on clean training data by the scoring service. Hold that denominator fixed across conditions. Also report RMSE in physical units, failed requests, fallback counts, and the worst event. Use the same time, target and event aggregation. Never omit failures from a mean without disclosing incomplete coverage.
- For sparse observation, retain start and end and provide a mask over the full forcing clock. Remove intermediate target observations, keeping the exact same underlying forcing and reference solution. An adapter that must coarsen the input changes the experiment. Test adapter compatibility first.
- Easy versus hard should measure the **same primary output** under different observation access. Score extra targets separately. For sensor identity at fixed count use the existing CSTR controls with either concentration or jacket temperature in addition to temperature. Use a matching design in a new system if two sensors can be exchanged without changing the scientific question. Separate future supplied trajectories from training-only measurements.
- The [measurement code and interface](PHASE_C_BENCHMARK_NOISE.md) are ready for sealed clean training splits. Preserve a common internal identity across renderings. Add the observation law to the new manifest. Validate that the public loader never exposes private files or alternate conditions. Check SD, target names, exact starts, forcing identity, reproducibility, and overwrite refusal.

**A useful preliminary result.** A1–A6 all show an order reversal under constant forcing and shifted observed starts. In a well-posed scalar differential equation with common parameters, identical forcing and common upstream preparation, trajectories cannot reverse order. At 5% noise the probability of detecting that violation with one prespecified order test is about 33% for A4, 75% for A5 and 50% for A6. At quarter sampling density it drops to 22%, 47% and 32%. These are design diagnostics. They do not establish which latent process caused a reversal, or measure forecast accuracy. Keep both strong and weak comparisons. See [the calculations](PHASE_C_BENCHMARK_NOISE_RESULTS.md).

## 4. Evaluate a discovery beyond compliance

For every design, write one sentence that a good model should be able to predict **without that sentence appearing in the construction prompt**. Store it with the scoring side. For example, a task can require an input to affect an output while leaving the persistence, sign, timing and magnitude of the response open.

1. **Test a prediction.** Define a matched control and intervention with the same starts, parameters and other independent inputs. Keep the forecast sets independent of the assessment outcomes. Predeclare how to handle negligible effects, ties, missing peaks and incomplete recovery. Score sign, magnitude, temporal response and recovery only where the design supports them. If other supplied channels change, identify the joint intervention explicitly.
2. **Test changed dynamics.** Keep a paired canonical and changed-law comparison at the same information level. Verify that the change alters the measured output beyond numerical uncertainty somewhere on the allowed training designs. If it is intentionally silent, mark it as a non-identifiability control. Report a match to the changed response separately from recovery of the actual term. A universal multiplier tests one kind of change. Add a second type of change on a small subset, such as a change in memory, if making broader discovery claims.
3. **Test hidden-state claims.** Compare hidden state values only with a justified correspondence and a transformation fixed before the held-out evaluation. Estimate any allowed alignment on training alone. Otherwise compare outputs under interventions and retain competing hypotheses that are observationally indistinguishable. Record whether an observed-only alternative is ruled out under explicit assumptions. A low rollout loss alone cannot certify the identity of a hidden state.

## 5. Assess the specification independently

Keep this track separate from the 136 forecast conditions. Start with one declared input–output question per eligible design. Use a matched training panel A and independent measurements B. Include a control and a pulse that returns to the original input. Plan at least one period with different current inputs and one with equal current values after different histories. Build the schedule first and count the available independent comparisons. Verify meaningful power. Reusing the same noisy control across pairs does not give independent pairs.

The current [assessment](PHASE_C_ASSESSMENT_SCOPE.md) supports a scalar output, common exact preparation, known positive Gaussian post-start SD, exact held inputs and independent events. Choose the SD and meaningful effect size before A from an instrument declaration or an independent calibration experiment. Do not recycle the linear-input forecast files under a held-input label. Do not infer a statistical verdict for a case that fails these assumptions. Record unsupported cases in coverage. If A led to the hypothesis, reserve independent evidence for testing it. Never use forecast validation or test labels to generate revisions.

| Wording | Which evidence matters? | Defensible output |
|---|---|---|
| Requires input influence | Does a matched response exist? | Retain with support or leave unresolved. |
| Silent about that input | Is an additional dependency indicated? | Propose a testable addition without calling the original wording false. |
| Forbids influence | Does the output change when only the input changes? | Challenge when supported and show the matched evidence. |
| Requires current-only influence | Can the difference persist after the inputs agree again? | Propose allowing memory if the restriction is contradicted. |
| Leaves current versus past influence ambiguous | Which consequences can be distinguished? | Keep compatible readings and report what remains open. |

Use the same evidence for all five readings of a single question. They are one experimental unit. During assessment temporarily remove the disputed restriction from both rival searches. Otherwise the constructor could force the answer. If testing how the wording changes the proposed model, rerun construction under each wording as a **separate ablation** and count its actual cost.

Balance the evaluation with absent influence, current-only response, strong and weak memory, and unexcited or confounded controls. Cross both true and false restrictions with informative and uninformative observations. Report false challenge rates among correct restrictions, detection rates among wrong restrictions, unresolved counts and reasons, probability scores and interval coverage. Break these down by measurement precision and informativeness. The nominal error bound applies per question. Predeclare multiplicity handling before claiming a whole-suite error guarantee. A change based on B needs untouched data for subsequent forecast evaluation.

## 6. Decisions and delivery to the project

| Draft §6 | Direction |
|---|---|
| 1. Wording | Default to mechanism roles. Make any required delayed route explicit. Put stronger direction statements in controlled variants. |
| 2. Operating points | Describe these as adapted driven systems. Document every changed law, parameter, unit and equilibrium, including A1 nominal supply. Qualify oscillatory regimes separately if claiming them. |
| 3. A6 | Label the two-state reconstruction and chosen parameters. Check both the positive equilibrium and invariant boundary. |
| 4. Scalars | Keep the RC circuit as a public verification task and the bistable example optional. Count them outside the partially observed suite. |
| 5. Chemotaxis | Add methylation as an easy-tier prediction target. Compare both tiers on activity. Require an initial response before counting recovery. |
| 6. Budget | Use Section 2 above. Retain the exploratory subset A1, A2, A3, A7, A8 and chemotaxis at one common seed for expensive methods. |
| 7. Observation quality | Implement both noise uses and the two sparse masks. Include fixed-count sensor swaps. Keep exact starts and exogenous signals in the initial study. |
| 8. Ecology | Seek an independently sourced ecology case with a distinct inferential challenge. Do not inflate domain counts while it is pending. |

**First return requested from Claude Code.** Provide the revised manifest and a training-only audit row for each proposed system and law. Include provenance, observed and hidden quantities, initialization and channel permissions, solver agreement after export, informative interventions, an observed-only control, noise scales, measurement masks, and eligibility for statistical assessment. State which checks are pending or inapplicable. Provide one complete public/private example plus a reader round trip before scaling up.

For forecasting, build the exported input knots first and use their interpolation in all generators and readers. The draft audit found 2.52–7.84% discrepancies relative to excursion from changing the input convention alone. The earlier full schedule checker covered A1–A6 canonical only. Qualify all adaptations separately, particularly the A3 voltage target, shared flux changes and equilibrium assumptions. Keep hidden scoring keys private. Verify provenance and redistribution rights before publication.

For the paper, preserve per-system costs, failure and seed records. Compare no-latent, fixed-latent and learned-latent capacities, an expert model, a driven linear model, a latent-capable baseline, and unrestricted versus specification-informed discovery with equal access. Audit derivative versus increment conventions and budgets. Record improvements under genuine interventions alongside compliance. These are analysis requirements and do not require a different rule for a particular benchmark.
