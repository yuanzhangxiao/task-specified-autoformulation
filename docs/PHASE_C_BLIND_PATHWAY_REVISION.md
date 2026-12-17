# Revising disputed input and mechanism requirements

December 17, 2026 · Training-only experiment · [Figures and decisions](../output/phase-c-specification-revision-20261217/REPORT.html) · [Earlier 19-case audit](../output/specification-decisions-20261217/REPORT.md)

The system can reject a restriction without knowing the correct replacement equation.
Keep three separate results for every disputed clause.

1. A **conditional deduction** eliminates a reading under explicit assumptions. Record the observations, error allowance and mathematical reason.
2. **Numerical support** ranks the fitted alternatives. It permits an experiment with a different model. It does not authorize rewriting a scientific requirement.
3. **Unresolved** preserves the question, any surviving alternatives and the reason for abstention.

These categories have no calibrated probability interpretation. This is an optional experiment at the structured specification boundary. It does not parse prose, launch an LLM or promote a model.

## Rechecking the original experiment

Eleven tasks supplied 19 obligations, each examined under five readings. These are 19 repeated questions, not 95 independent cases. The three informative inputs were Cf, Tf and Tjf on CSTR-hard. Twelve other inputs changed alongside supplied signals, and four lacked matched schedules. Two T2-easy numerical suggestions remained open.

| Reading | Conditional action on 3/19 | Reference agreement | Other 16 |
|---|---|---|---|
| Reference | Support the required response | 3/3 | Leave open |
| Incomplete | Propose adding a response | 3/3 | Leave open |
| Incorrect | Reject the prohibition | 3/3 | Leave open |
| Overly restrictive | Allow dependence on past input values | No independent history label | Leave open |
| Ambiguous | Retain only the history-dependent reading | No independent history label | Keep the alternatives |

The first three scores assess the need for a response only. Neither the exact mechanism nor the correctness of the entire edited specification was labeled. With equal deterministic predictions, at least one point error is half the observed gap or larger. If the allowed error is smaller, the assumed equality cannot hold. The audit rechecks this arithmetic from the archived records. The new experiment below recomputes contrasts from the training events.

## New experiment A · input path and direction

**Inputs.** Anonymized roles, observed initial targets, public training schedules, auxiliary values and fixed covariates. Assume a unique deterministic response, common causal initialization when the observed starting information agrees, and faithful supplied signals with shared interpolation. The tolerance is a sensitivity setting of 1% of the pooled training standard deviation for each output. It is not a measured bound on noise. Uncontrolled initial differences, unrecorded inputs or larger errors can defeat a deduction. Disable the paired deductions for free hidden preparation.

**Algorithm.** For each supplied input and observed target, with no reference label or previous model, do the following.

1. Check that matched training preparations do not already conflict with identical forcing. Compare pairs for which the remaining inputs agree and other supplied histories still match through the observation. Rule out independence if an observed gap exceeds twice the tolerance. If the input values have become equal again, also rule out a response solely to the current input. A measured state can retain history.
2. On ordered input histories check if the output order contradicts a proposed uniform direction. This concerns the total response over time. It cannot fix the sign of an individual term. Separately, a strict reversal of output order after all supplied signals coincide contradicts a unique scalar ODE driven only by those signals. Count this last finding once per target.
3. Generate competing models from scratch. Given the supplied vector $x$ and one output $y$, fit

   $$
   \dot y=a-py+b^\top x+z,\quad
   \dot z=c_0-qz+c^\top x,\qquad
   y(0)=y_{\rm observed}(0),\quad z(0)=0.
   $$

   For the challenged driver allow neither coefficient, only $b_i$, only $c_i$, or both. Leave other gains free and fit a separate scalar control without $z$. These choices allow a path but do not force a large effective gain. The model with only $b_i$ can remember the input through $y$. Each probe models one target. Its other targets are not supplied as future values.

4. For each family, fit on every complement of one training event, then refit on all events. Use exact linear propagation for linearly interpolated signals. At fixed positive rates the remaining coefficients solve a linear least-squares problem. Use six log-spaced choices per rate between inverse duration and inverse largest step. The exploratory refinement starts from the grid solution and permits 18 nonlinear evaluations of the log rates with the same bounds, solving for the linear coefficients each time.
5. Average post-initial MSE equally over omitted events and divide by pooled training variance. Require adequate prediction (NMSE at most 0.1), variation within at least two events, and no exact affine confounding for a numerical preference. Keep near ties within 0.01 normalized RMSE and prefer minimal paths. A mathematical result can still stand when numerical advice is unavailable.
6. Freeze all vectors, initial conditions, names, event IDs, scores, contradictions and decisions. Recheck whether the preferred all-training vectors match the direction and magnitude of **every** recorded contrast to within twice the point allowance. This is necessary for the contrast check. It cannot certify a full model.
7. Only then read the reviewed input requirements. Extract a single atom and its endpoint when specified. Evaluate the reference and its opposite separately. For a generic use obligation, one affected target suffices. For a named endpoint, evidence about a different target is irrelevant. Leave unmentioned edges unscored. Amend a ban if a contradiction exists, otherwise defer. For diagnosis also score what acting on the numerical preference would have done.

**Results.** The 28 variants collapse to 22 distinct masked training packets. There are 72 input-output questions and 48 input obligations, including 24 with explicit endpoints. The units of analysis differ.

| Evidence on public requirements | Rate grid | Continuous refinement |
|---|---:|---:|
| Conditional amendments agreeing with reference | 16/16 | 16/16 |
| Unaltered requirements changed by a deduction | 0/48 | 0/48 |
| Additional numerical suggestions agreeing | 25/28 | 20/28 |
| No suggestion | 4 | 4 |
| Named endpoints agreeing if suggestions are acted on | 24/24 | 20/24 |

Of 48 flipped clauses, the guarded rule amended 16 and deferred 32. The reference requires 46 inputs and forbids two. Always requiring an effect would agree 46 times. These numbers evaluate selective diagnosis on a highly imbalanced panel. They do not demonstrate accurate recovery of general specifications.

At the pair level, 24 bans failed. In 18 of these cases both uniform directions failed, in six one direction failed. Twelve task-output combinations contradicted a scalar response. Of the 24 pairs, eight had a numerical preference on the grid and twelve after refinement. No preferred vector among them passed every recorded contrast. Alternative responses in one equation can compensate for failures in another. Preserve all alternatives for joint checks as recommended in [Orion’s handoff](../work/agent-comms/2026-12-16-orion-upstream-recovery.md). This experiment does not run Orion’s upstream recovery.

**Known equations.** Eight seeds each give three active forms with an independently varied sham and one two-input confounded case. The grid recovered 0/8 direct, 4/8 mediated and 8/8 combined forms. Refinement recovered 8/8 in each class. Both runs favored omission in 24/24 sham roles and deferred in 16/16 confounded roles. The ordering test excluded the wrong direction in 16/16 monotone examples and both directions in 8/8 sign-changing examples. These are matched, noiseless controls. The same active schedule occurs with different sham schedules. Exploratory refinement followed inspection of the first grid failures. It improved these controls while reducing public agreement.

## New experiment B · is transfer required or forbidden?

A manual adapter labels existing survey columns for the two stores, areas, known initial levels, local inflows and thresholds. No label specifies connectivity. The generic solver gets the same role schema and candidate families for both conditions. Neither the reviewed answer nor a benchmark identity chooses an equation. This is a physically structured experiment, not a claim that arbitrary scientific prose can be mapped to these roles automatically.

If a store of constant area $A$ has only local inflow $u$ and nonnegative discharge, then

$$
h(t) \le h(0) + A^{-1}\int_0^t u(s)\,ds .
$$

The check assumes exact initial level, area and piecewise-linear forcing. A violation requires another source or a broken premise. It cannot identify that source uniquely. Generate both local storage and conservative transfer with threshold outlet powers from one to two. Fit up to six candidates per family per fold with two starts and at most 200 evaluations per start. Each panel has six training events and one final refit. Each ranking used 336 candidate fits. Score forecasts with the fitting complement's standard deviation. The chosen model must also pass the physical checks.

| Panel | Events above local bound | Local NMSE | Transfer NMSE, ranked | Transfer NMSE, diverse |
|---|---:|---:|---:|---:|
| Coupled, clean | 4/6 | 0.6980 | 0.2023 | 0.00001458 |
| Coupled, noisy | 4/6 | 0.6987 | 0.0001113 | 0.0001113 |
| Independent, clean | 0/6 | 0.00001906 | 0.003984 | 0.003984 |
| Independent, noisy | 0/6 | 0.0001086 | 0.01642 | 0.01642 |

Both 1% and 10% SD allowances gave these exceedance counts. A model can fail the physical bound even when neither fitted alternative is adequate. The initial ranking had three agreements and one abstention. On the clean linked panel, all six shortlisted transfer models in the problematic fold shared the same measured outlet exponent. Reserving one slot per outlet law before filling by interval error recovered the peak under the same budget. This exploratory ranking agreed on four panels sharing six schedules. Evidence for isolation remains numerical. A sufficiently small transfer can approximate the local prediction.

## Reproduction

Use the project environment and the public training packets. The first command also needs the prior sealed diagnostic. All fits support deterministic resume and refuse incompatible saved artifacts. Rerun a command with the same arguments to reuse its completed records.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.audit_specification_decisions
python -m scripts.run_blind_pathways --workers 4
python -m scripts.run_blind_pathways --workers 4 --refine
python -m scripts.run_blind_transfer --review
python -m scripts.run_blind_transfer --review --diverse
python -m scripts.report_blind_pathways
```

The report uses task names only to show examples after scoring. No official validation or test data enter the experiment. The proposed amendments are records for review. A downstream joint constructor still has to realize and independently check them.
