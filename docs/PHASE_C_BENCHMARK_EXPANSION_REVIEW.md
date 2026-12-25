# Benchmark expansion decisions for Claude Code

25 December 2026 · Joint review by Astra and Orion of the 22 November v1 draft. This is a recommendation for the next design revision. No official prompts, generators, data, splits or leaderboard scores have changed.

**Proceed with staged construction. Hold the release and large runs until the checks below pass.** The strongest response to the breadth concern is a primary comparison on nine distinct new system designs, with separate controls for observation access, labels, altered dynamics and specification quality. Count original systems, related mathematical structures and experimental presentations separately.

## Decisions requested in section 6

| Item | Recommendation for the next draft |
|---|---|
| 1. Clause strength | Use a role as the default. Say explicitly when the influence must pass through a changing internal quantity. A bare contribution permits a direct path. Put the stronger A1 and A5 direction claims in controlled variants, with the variable held fixed and the range stated. A total output difference cannot establish a partial derivative at fixed hidden state. |
| 2. Operating points | Accept the changes as new *driven adaptations*. Provide a line-by-line mapping from source to implemented equations, parameters, forcing, units, preparation and time scale. Include the change of nominal supply from 0.07 to 0.7 in A1. Preserve an independently qualified oscillatory stress case if oscillations are a claimed capability. Do not compare a modified task as the original published task. |
| 3. Laser | Keep A6 as a separately documented two-state reconstruction. With the draft constants, the positive branch at nominal pump has inversion 1 and photon level 0.8. Test both that preparation and the invariant zero-photon control. Cite the unreduced law and mark all chosen parameters. |
| 4. Scalar group | Use one RC circuit as a public verification example. Keep the bistable scalar as an optional control showing how the measured state can carry memory. Leave these outside the primary count of partially observed systems. Give the scalar controls and chemotaxis distinct group identifiers. |
| 5. Chemotaxis | Measure methylation as an **additional prediction target** on easy. Give its start and training observations, then forecast it. Compare both tiers on activity. Report methylation separately. A future methylation trace is an optional oracle-assisted readout experiment. Check initial response, recovery and late offset separately, including censored recoveries and no response. |
| 6. Grid and costs | Stage the 37 presentations as below. Use one execution plus a reproducibility check for deterministic methods and three fixed seeds for stochastic ones. If LLM-SR is expensive, freeze A1, A2, A3, A7, A8 and chemotaxis on canonical named hard, one seed each. Compare every method on this common subset and call it exploratory. The draft estimate gives about 348 hours. |
| 7. Noise | Keep a clean primary forecasting track and add a separate known-noise experiment for scientific claims. Declare noise independently of fitted residuals. Preserve exact starts, clocks and inputs initially. Include strong, weak, unexcited and perfectly confounded interventions. |
| 8. Ecology | Recruit an independent ecology author for a system with a distinct inference problem such as a hidden recruitment delay. Qualify it separately. Hydrology can contribute another domain. It does not close the ecology gap. |

## Build order and denominators

| Stage | Added presentations | Cumulative | Scientific question |
|---|---:|---:|---|
| Named, canonical, hard | 9 | 9 | Does a method work outside the glucose family under partial observation? |
| Named, canonical, easy | 9 | 18 | What changes when a second state is measured? Use the same simulated paths and report error on common outputs. |
| Anonymous, canonical, hard | 9 | 27 | How much does the task description contribute? Preserve permissions. Distinguish changing labels from removing units or descriptions. |
| Anonymous, changed law, hard | 9 | 36 | Does a plausible change in the law defeat recognition or expose a fragile model? |
| Named, changed law, hard for chemotaxis | 1 | 37 | Complete the naming by law comparison on one design. |

The proposed cut to retain only named canonical easy cases saves **zero** runs. Those are already the only easy cases. A full hard crossing would add eight named changed-law cells for 45 presentations. Keep the nine canonical hard designs as the primary breadth table. Report the prior suite separately. Also average within the close relatives A1/A5/A6 and A2/A4 before averaging those groups and the remaining individual designs. Predeclare that sensitivity analysis. Different seeds, wordings, events and observation masks are repeated measurements.

## Fix before generating the release

1. **Agree on the input between samples.** For the frozen forecast interface, publish knots, use their piecewise-linear interpolant in both generators and evaluators, and restart the solver at each change in slope. If instantaneous jumps matter, explicitly version a held-input track and split integration at jumps. Both sides must read the same signal. The probabilistic module currently supports exact, right-continuous held inputs only. Never reinterpret a linear ramp as a step to obtain a score.
2. **Qualify each law and presentation from one manifest.** Orion reproduced 26 canonical checks for A1 through A6 (156 runs). The shared checker ends there. The selected checks for rivalry, SEIR and chemotaxis do not establish a full pass for these systems or any altered law. Require declared starts, same preparation for each intervention pair, finite trajectories, valid ranges, conservation when applicable, solver agreement and response sizes by target. A transient initial seed may be reproducible without being an equilibrium. Compare a changed-start intervention to its own changed-start control.
3. **Use a second implementation for the reference.** Run numerical convergence checks, load the actual exported samples through the public interface and compare the round trip with a reference using those exact samples. Use an independent source and licensing review. Do not claim every stimulus is physically manipulable without a justification. Flag deliberately idealized controls.
4. **Separate information from mechanism.** A3 scores voltage, so verify that voltage responds. Preserve periodic phase conventions. For A5, the proposed multiplier is one at nominal equilibrium, yet its derivative changes the local law. It can turn a stable focus into a node. Recheck whether hidden dynamics still matter after perturbation. For A7 vary each stimulus independently, jointly, and under asymmetric backgrounds. For A8 use a fixed seed consistent with conservation and avoid shifting one component in isolation. Observing the upstream exposed state on easy would change the information available more directly than a downstream recovered state. For chemotaxis use the computed equilibrium when centering a perturbation.
5. **Make the interface usable outside this project.** Ship a public task, machine-readable permissions and claims, event ID, clock, exogenous values, observation and target masks, start policy, units and interpolation. The main submission is an open-loop trajectory array. An explicit graph is optional for a separate structural analysis. Publish a baseline reader, a reference scorer and a small verification case. Report unsupported claims and failed forecasts. Never silently weaken a requirement.

### Why the interpolation check is urgent

Orion compared a rectangular pulse at template time 8–12 with the linear interpolant of its 601 supplied samples. The equations and sampled inputs were identical. The ratios below are the norm of the resulting difference divided by the norm of the original excursion, not NMSE. Two solvers on the linear convention agreed to within $5\times10^{-10}$.

| Output | A1 ADP | A2 iodide | A3 voltage | A4 nutrient | A5 X | A6 photons |
|---|---:|---:|---:|---:|---:|---:|
| Difference as a percentage of excursion | 5.79% | 7.84% | 4.65% | 3.58% | 2.99% | 2.52% |

### A portable check before fitting

The [circuit reader check](../scripts/check_benchmark_forcing.py) requires only Python 3.10 or later. Both conventions use the same irregularly spaced samples, nonzero initial voltage and first-order relaxation. The resulting voltage traces differ by as much as 0.442 V. This deliberately simple problem tests whether the benchmark writer and a downstream reader agree about what happens between samples.

~~~bash
python scripts/check_benchmark_forcing.py --convention linear > request.json
~~~

Pass the request through the actual input reader, integrate the specified equation and save the voltages as a JSON object with one field `y` containing all nine values, including the start. Check that array with

~~~bash
python scripts/check_benchmark_forcing.py --convention linear --check predictions.json
~~~

Use `held` for the distinct held-input track. Add `--reference` to the first command to inspect analytic answers separately. Exit codes are 0 for a match, 1 for a mismatch and 2 for malformed input. A mismatch can identify the other convention without silently accepting it. The absolute tolerance of $10^{-7}$ V checks numerical agreement on this noiseless control only. It does not define acceptable forecast error. The [tests](../tests/test_benchmark_forcing_check.py) compare both conventions against separate interval integrations and exercise the project's linear input reader. Each generator still needs a check on its own exported inputs.

### Evidence that the measured output alone can be insufficient

A useful **partial observability check** emerged from the same audit. Two runs starting in different orders crossed under identical forcing in these six canonical hard tasks. With well-posed unique evolution, a scalar state equal to the observed output, shared parameters, identical time and forcing, and no additional changing covariates, this cannot happen. At a meeting point the two future solutions would coincide. A strict order reversal rejects that scalar explanation. It does not identify a particular hidden mechanism. Apply the check with integration uncertainty accounted for. Multi-output systems need a different check.

## Two independent tracks

**Forecasting.** Keep 16/4/6 training, validation and test events where qualified. Use the [frozen scoring rules](PHASE_C_FORMAL_FREEZE.md) for continuity. Measure every requested rollout, scaling by training variability, excluding starts from the scored errors. Average over time, targets and events with explicit failure and fallback accounting. Include raw RMSE, coverage, maximum event error, and the median as secondary outputs. Freeze how static targets, failed forecasts and near-zero contrasts are handled. Report the primary metric per system. Keep models that use future measured signals in a distinct information tier.

**Assessment of a claim.** Predeclare an input and output. Create matched training experiments A and an independent assessment panel B, with the same starts and other forcing histories within each matched set. Include both a period at different inputs and a later period at equal inputs after different histories. Do not reuse validation or test observations for specification revision. If B is used to revise, evaluate the resulting forecast on a separate untouched split. Include an absent-path negative control, a current-only law, memory, and a genuine pathway that stays inactive over the supplied interventions. Score behavior across the allowed interventions separately from its size on the measured ones. A system with an untestable path stays in the denominator for coverage.

| Prespecified wording for one input and output | Interpretation | What to report |
|---|---|---|
| Required | Some input influence | Evidence of influence or unresolved. Absence of evidence alone cannot refute a requirement. |
| Unspecified | No assertion | Suggest an addition only if warranted. An omission can leave a valid specification incomplete. |
| Forbidden | No input influence | Report uncertainty and a matched witness if contradicted. |
| Current value only | Input can matter only through its present value | A difference after the inputs agree can refute the restriction. |
| Current or history | Two allowed readings | Keep alternatives unless a reading is excluded. This tests physical consequences, not author intent. |

These five controlled versions share the same signal and graph fits. They count as one experimental unit. Use a matched control within each panel, never the same noisy series across panels. Keep raw data, simulator keys and expected decisions separate from construction. Give every method the same observable contrasts. Score attribution to a hidden pathway only with an explicit correspondence and report its applicability.

Run `python -m scripts.probability_challenge.example --folder output/circuit-check` for a self-contained, noisy RC control including all five readings. It is a verification example with its own design and zero-order hold. It does not count toward the nine new systems.

## Public release

Consider a versioned Hugging Face dataset once the generators, source terms and redistribution rights are reviewed. The Hub supports [dataset cards](https://huggingface.co/docs/hub/datasets-cards) and [configuration-specific files and splits](https://huggingface.co/docs/datasets/en/repository_structure). Separate configurations by information contract. Keep test answers and private simulator annotations out of the public repository and its history. Publish a manifest and checksums, code and environment versions, per-system source and license, split definitions, access rules, failure accounting and a changelog.

The review is based on the local 22 November design draft and Orion’s supplementary numerical audit dated 25 December. The detailed review in `work/agent-comms/2026-12-25-orion-benchmark-review.md` also lists baseline controls, structural scoring limits and additional system checks.
