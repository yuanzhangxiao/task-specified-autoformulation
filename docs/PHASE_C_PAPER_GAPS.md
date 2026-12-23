# Which experiments are still needed?

23 December 2026 · [Paper claims](PHASE_C_PAPER.md) · [Device diagnosis](PHASE_C_FAST_INPUTS.md)

**Priority 1 is complete for one input–output question.** The
[new blind comparison](PHASE_C_CONSTRUCTED_RESULTS.md) used fresh
synthetic systems. It made no change to the registered forecast method,
its validation comparisons or the primary test. Keep those results closed.
A claim of competitive forecasting still requires the matched comparison
in Priority 2. The remaining prospective designs require registration.

## 1. Connect model construction to the statistical decision

**What changed.** We used the portable graph constructor to fit rival
explanations on training experiments, held the queried clause out of
construction and used the resulting distributions to rank evidence from
independent interventions. The procedure detected 126/192 real effects
and identified memory in 29/96, versus 107 and 22 for magnitude alone.
Both made three wrong exclusions. The registered advantage over magnitude
held. Superiority to a broad fixed set of fitted equations remains
unresolved, and a small fixed set scored one more point than graph search.
See the [registration](PHASE_C_CONSTRUCTED_PLAN.md), [theory and method](PHASE_C_CONSTRUCTED_METHOD.md)
and [reproduction instructions](PHASE_C_CONSTRUCTED_REPLAY.md).

**What remains open.** These results address one influence and history
query on a real-valued output under a declared measurement law. A future
claim about arbitrary coupled systems, different measurement assumptions
or gains after changing an equation would need a separate study.
In particular, the earlier controlled study used a separate fitted bank of
alternatives. The 28-task study froze one deployed forecast per presentation.
Its specifications lacked a measurement law. Exact comparisons were
available for only 12 of 40 numerical-panel queries before setting aside
fitting data. Treating those 28 forecasts as 28 demonstrations of
calibrated specification revision would overstate the evidence.

### Original design rationale

The following design proposal predates the study. The registration linked
above specifies the implemented comparison and error allocation.

**The minimal experiment.** Use a separate generator and evaluator. Choose
a fresh collection of systems within the constructor's supported
interfaces. Keep the generating graphs, coefficients, behavior labels and
assessment observations hidden from search. Reserve one input and target
per system. Balance cases with no effect, current-only influence and
history dependence. Include indistinguishable pairs, weak effects and at
least one set of dynamics outside the proposed equation vocabulary.
Include an algebraic output where a pure current response is intended.
Check that each formal task admits its intended behavior before scoring.

1. Supply a formal task and training events A. Vary only the status of
   the queried assertion across the five readings. Preserve the initial
   conditions, units, channel roles and other scientific requirements.
   Keep an explicit route for alternatives that violate a *queried*
   assumption. Rejecting those alternatives by construction would make
   the test circular. Use one common bank when the five interpretations
   are logical projections of the same query.
2. Construct and fit alternatives on A. Label them by their possible
   input–output behavior. Freeze any probability weights, scales and
   predictive scores before seeing independent responses B. A top fit
   does not define a prior. If a class is absent, record the gap, retain
   the calibrated comparison when its assumptions hold, and withhold
   unjustified posterior odds. Include failed searches in the denominator.
3. On B, change the queried driver while keeping preparation and other
   supplied histories identical within each comparison. Returning pulses
   create equal current values after different histories. Include sustained
   commands as a control. Compare known Gaussian errors with a separate
   whole-event exchangeability experiment. Do not estimate measurement
   noise by fitting the same ODE residuals.
4. Compare the **same assessment outcomes** using magnitude alone, the
   earlier small fitted bank, the automatically constructed bank and an
   uncalibrated posterior threshold. Fix the size of each comparison
   before opening B. Reveal behavior truth only after saving decisions.
   No reuse of B for searching, editing or selecting models. If a revised
   forecast is the claim, evaluate the revised model on an independent C.
5. Report false exclusion, erroneous bans challenged, memory detected,
   unresolved decisions, bank failures, model complexity and computational
   cost. Distinguish surviving truth from unique recovery. Pair comparisons
   by independent design block. The same five logical questions on a
   case cannot multiply the sample size by five.

For a concrete starting design, eight independent pairs of distinct
matched preparations with within-pair error symmetry permit $2^8=256$
whole-pair assignments. At level 0.025, at most six ranks qualify before
handling ties. Count this separately for the memory comparison, which
also needs a return to a common current value. More time samples in one
pair do not create these assignments. This is a feasibility calculation,
not a power guarantee. For formal sizing, specify the smallest useful
response, error covariance, desired precision and paired gain first.

**Decision rule for the paper.** Claim empirical usefulness of the learned
ranking only if the prespecified paired contrast against magnitude alone
supports it while the false-exclusion audit is satisfactory. Compare the
constructed and small banks explicitly. A null difference leaves the
coverage result intact but weakens the case for the larger bank. An
assumption violation is a separate stress test. Do not turn the theoretical
bound into a required realized percentage in a small finite study.

## 2. Compare external methods under the same information and score

**What is reusable.** A read-only scan of 19 frozen Phase C development
plan files at Git revision `983c4c4784093b79da460855023f3fc3f52df661` found
nine matching task IDs and exact public-document digests. These are plans,
including seed extensions and alternative configurations. They are not
19 independent methods or proof of completed runs. They cover named
canonical T1 and T2 at both difficulties, named CSTR at both difficulties,
the functional easy device and the two clean basin tasks.

| Coverage question | Count | Implication |
|---|---:|---|
| Exact task and prompt | 9 / 28 | Candidate artifacts to locate and audit |
| Numerical panel represented by any matched task | 9 / 16 | Optimistic overlap that allows other presentations of the same data |
| Presentations on panels absent from this inventory | 12 / 28 | They account for **88.1%** of the frozen method's test loss |

The seven missing panels are perturbed T1 and T2 at both difficulty
levels, the hard device and both noise-1 basin panels. The share above
uses the official presentation weights and **only the frozen method's**
errors. It says nothing about baseline accuracy. This inventory covers
the stated plan files. Other campaigns may exist. Old Phase B scores,
prior validation results and corrected Phase C test scores are separate.
A common prompt digest alone cannot certify common trajectories,
allowed histories, normalization or rollout semantics.

**Smallest fair comparison.** Retain a transparent sparse equation search
and a latent dynamical model with the same access to supplied histories.
Include a specification-informed baseline or a matched version of the
same constructor with only the relevant mechanism restrictions removed.
This last comparison asks what the scientific information contributes.
If a language-model claim remains, add a preselected symbolic program or
equation search with explicit causal and cost accounting.

* Freeze the task, all training rows, allowed initialization, full supplied
  histories, evaluation grid and primary metric. Use the same six requests
  per presentation on a fresh, independently locked panel. Pair each
  method to the same rows. Use all public starts and no later target
  updates. Keep the full roster, including the difficult cases.
* Report which methods receive the formal requirements and what each
  receives if it cannot read them. Preserve each method's declared
  derivative or one-step semantics, integration convention and candidate
  selection policy. Under a common training-only policy, any internal
  validation split comes from training. If a native evaluation uses more
  selection data, label that comparison separately.
* Pin the candidate budget, stopping rule, hardware and seeds. Charge
  search, fitting, failed attempts, inference and retries. Compare quality
  at a common resource envelope and also report actual resources. Optimizer
  calls alone cannot equate symbolic, neural and language-model searches.
* Predeclare failures, invalid look-ahead and substitutions. Report
  coverage and the registered primary mean only on a complete denominator.
  A separate fully specified fallback analysis can support a different
  comparison. Never average away failed rollouts or drop difficult methods
  case by case. Report paired differences by numerical panel, per-system
  results and sensitivity to the largest contributors.

If the original baseline models and inputs can be authenticated as fixed
before test access, a separate retrospective comparison on the existing
requests may still be informative. State its timing. Comparisons designed
after seeing errors should use fresh outcomes for confirmatory claims.
A full rerun of the unchanged primary on the same requests adds no evidence.

## 3. Decide which broader claims to pursue

| Proposed claim | Existing evidence | Missing comparison or narrower wording |
|---|---|---|
| The algorithm generalizes to new scientific systems | Held-out interventions in familiar mathematical families. Four basin presentations used new storms fixed after validation. | Have an independent group contribute unseen systems after locking the routes. Report unsupported tasks, cost and performance without solver changes. Until then claim transfer to new schedules within this suite. |
| The procedure recovers hidden mechanisms | The ordered test can challenge a ban on all influence or a restriction to current values. A compliant path may have negligible effect. | Use behaviorally equivalent graphs as controls. Score intervention predictions and identifiable invariants. Only compare hidden trajectories under a justified alignment fixed without test data. |
| Science constraints improve prediction | Early constraints save work on a finite menu. | Compare the same model class and compute with and without scientific clauses while retaining access and domain restrictions. Early versus late application of identical checks does not answer this. |
| Revision reliably improves rare responses | Some specified responses improved during training. Validation had no designated rare-response opportunities. | Compare frozen parent, longer refit, expansion and graph repair on fresh matched interventions. Record collateral losses and number of changed states. |
| Results are stable across construction runs | Replays verify numerical reproducibility. Equivalent task labels can share data. | Perturb allowed declaration order and numerical starts prospectively. Compare response classes and matched rollout errors, with graph equivalence under latent renaming where possible. |
| An LLM broadens the mathematical family in practice | The optional 20B swaps sometimes supplied usable operations. The combined arms reproduced all primary validation trajectories. | Keep this secondary. Test unseen operators with a locked grammar and a common downstream budget only if retaining this claim. |
| A model is biologically or physically interpretable | The procedure favors smaller edits locally and returns explicit equations. | Report the full model's states, nonlinear operations and parameters. Role names and small edit sizes alone cannot establish scientific interpretation. |

### A focused study of the device failures

Separate frequency, amplitude and earlier history. Freeze a grid spanning
the boundary of the slower training inputs, add both upward and downward
sweeps, and vary the starting phase. Include command pairs with identical
late segments and different prefixes. Use new realizations and new
schedules. Cross two training designs, with and without examples of rapid
reversals, with three nested search budgets for the output function, the
existing internal dynamics and one additional internal time scale. Give
each search the same total fitting effort. Retain a sensor-rich reference.

Compare the same forecast loss and the across-cycle changes at matched
phase. Gains from extra rapid examples within the same family indicate
information or estimation sensitivity. Gains from refitting the internal
equations at fixed information implicate the earlier fit. Further gains
from a wider family at matched cost support a representation limitation.
The causes can coexist. No result identifies a unique latent graph.
This study is worthwhile if explaining the failure is a central claim.
It need not delay a paper reporting the current result honestly.

## What can stop now?

The official rollout, score reconstruction, training-versus-validation
comparison, finite-menu audit and controlled blind assessment are already
documented. Keep the negative ablations. Another general round of
equation tuning, a larger LLM or repeated scoring of the same test cases
would leave the external comparison unanswered.
