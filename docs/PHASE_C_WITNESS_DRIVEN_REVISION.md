# Expanding equation families from trajectory discrepancies

The decision is whether to keep the current model, fit a small revision, or enlarge the family of revisions. A discrepancy is an observed feature, its predicted counterpart and the tolerance they exceed. The first implementation handles sampled peaks and protects previously accurate features, including recovery. The two experiments use the same Python controller and peak matcher.

| Step | Inputs and operation | Decision or record |
| --- | --- | --- |
| 1. Locate the discrepancy | On each fitting event, compare the observed and model-predicted peaks after the declared onset. Match peaks in time order, favoring prominent peaks within the timing tolerance. Record missing, extra, shallow, mistimed and mis-sized peaks. | Keep the observed and predicted times, magnitudes, prominence and normalized errors. Stop generating peak edits when all peak witnesses clear. |
| 2. Profile the current family | For each eligible, nonnegative, dimensionless drive in the receiving equation, replace its value by a saturating response. The original gain remains adjustable. | Fit on whole fitting events, record both improvement and regression, and retain competing supported edits within a branch limit. |
| 3. Expand the family | If no supported profile clears the fitting checks, compose every ordered pair of distinct drives. One drive can now attenuate or amplify the other. | Rank supported original and expanded forms together. Stop after the registered operators or branch budget are exhausted. |
| 4. Refit the nominees | Give each nominee and the unedited equation a matched optimization allowance. Include the inherited parameter vector as a feasible starting model. | Keep the best parameter vectors under the fitting criteria. Preserve the original model separately. |
| 5. Select or abstain | Forecast separate selection events. The T2 policy protects each previously passing peak, recovery and other measured criterion. Require nonincreasing mean peak discrepancy and mean three-target NMSE with improvement in at least one. | Record every eligible branch, why each rejected branch failed, and which forecast represents the fold. A tie favors fewer added parameters. |
| 6. Assess | Freeze choices across folds before running any omitted forecast. Assess curve errors, individual features and joint success. | A useful edit can still fail acceptance. Exhaustion of a bounded search leaves the unresolved discrepancy available for the next revision. |

For a drive \(x\geq 0\), the initial change is \(x/(1+c x)\) with \(0\leq c\leq16\). The extension is \(x[1+c\,y/(1+y)]\), with \(-1\leq c\leq1\). These edits retain a nonnegative drive, recover the parent at \(c=0\), and introduce a maximum of one new coefficient and zero states. Exchanging \(x\) and \(y\) gives a different hypothesis. With \(d\) declared eligible drives the controller examines at most \(d+d(d-1)=d^2\) forms. Profiling cost is additional to fitting shortlisted branches. Peak alignment costs \(O(mn)\) for \(m\) observed significant maxima and \(n\) predicted local maxima.

**What is portable.** The controller takes declared drive names, discrepancies and an evaluator that can forecast an edited model. Its operator generation and stopping rule have no benchmark or source names. A model adapter specifies eligible terms, normalization, how to substitute an edit in the ODE, applicable criteria, and how to estimate coefficients. This pilot scopes the receiving equation and the event window in the adapter. Establishing those automatically across arbitrary equations, admitting new latent states, and extending to signed or dimensioned sources require further work.

**What the evidence means.** Passing a peak tolerance on one event gives no structural identifiability guarantee. The screen can retain two explanations when the available inputs vary together. Failure to find an improving fit with a finite grid and a local optimizer leaves better coefficients and other families possible. A new state or operator should be justified by a residual pattern that repeats across fitting events and tested on separate selection events. An LLM can suggest such a mechanism through the existing restricted expression representation in a future extension. This implementation used deterministic expansion throughout.

**Reproduction.** The T2 comparison uses the four pre-existing training folds. Each fold uses eight fitting events, four selection events and four omitted events. The leave-one-event-out coefficient profiles condition on an inherited model that saw all eight fitting events. The omitted schedules have been inspected in earlier development. The synthetic experiment uses fresh sampled forcing schedules and a known filter structure. The separate two-schedule capacity calculation uses measured glucose, and answers whether a reachable coefficient vector can explain those two trajectories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_witness_revision --workers 4
.venv/bin/python -m scripts.check_witness_revision_transfer
.venv/bin/python -m scripts.check_t2_witness_capacity
.venv/bin/python -m scripts.check_t2_witness_screen
.venv/bin/python -m scripts.report_t2_witness_revision
```

[Forecast report, equations and plots](../output/t2-witness-revision-v1/REPORT.html)

[Follow-up experiment on reserving exploratory fits and readiness for testing](PHASE_C_EXPLORATORY_FITS.md)
