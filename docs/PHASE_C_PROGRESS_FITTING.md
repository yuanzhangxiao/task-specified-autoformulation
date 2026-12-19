# When should a fit continue or restart?

[Implementation](../src/autoformalism/research/fit_progress.py) · [Paired experiment](../scripts/run_progress_fitting.py) · [Training receipts](../output/orion-progress-20261218/verified-pilot/summary.json) · [Earlier allocation study](PHASE_C_ADAPTIVE_FITTING.md) · [What the graph can establish](PHASE_C_REVISION_GRAPH_ANALYSIS.md)

This is an opt-in experiment on the existing protected fitter. The model generator, revision menu, default optimizer, acceptance checks and selection rule stay fixed. The allocation rule uses only the fitting subset, optimizer history, number of free coordinates, declared parameter scales and independent replay. It has no benchmark names, target names, event IDs or physical thresholds.

## What counts as productive progress?

The overall least-squares solve fits normalized trajectory errors, with equal mass for each event. Let \(L_k\) be the mean squared weighted residual at the \(k\)-th distinct, accepted, sampled-feasible point of one solve. Include a feasible initial vector as the starting reference. The solver often evaluates a full set of nearby points merely to estimate derivatives. These evaluations, rejected trials and invalid rollouts **cost calls**. They supply no evidence of successful optimizer steps. The monitor matches the optimizer callback to the actual evaluated vector. Changing integration grid, objective or start clears the history.

At an allocation boundary, measure the fractional improvement over four accepted steps,

\[
 g_k=\frac{L_{k-4}-L_k}{\max(L_{k-4},64\epsilon_{\rm machine})}.
\]

| Evidence on this solve | Action |
|---|---|
| \(g_k\ge 10^{-4}\) | Continue the current solver in place for at most \(4(p+1)\) more residual evaluations, where \(p\) counts free coordinates. Reassess at the next boundary. |
| Smaller gain with two windows available, and the previous window was productive or the latest scaled step has shrunk by more than 20% relative to four steps ago | Allow one grace extension per solve. |
| Both four-step windows have small gains, without an applicable grace extension | Record a stall. |
| More than \(2(p+1)\) evaluations since the last accepted feasible point, with a valid last iterate | Record a stale solve. |
| No feasible iterate, too little history, or a productive previous window with grace already exhausted | End the extension request. None of these by itself justifies perturbing the start. |

The step size is the largest absolute coordinate change divided coordinatewise by the maximum of the two magnitudes and the coordinate's unit. The latter is the larger of 0.01 and the absolute declared value. The \(p+1\) unit approximates one residual and its forward-difference Jacobian. Rejected trials can reduce the number of completed steps per extension. The four-step window and \(10^{-4}\) threshold are engineering choices. The threshold uses the square root of the solver's \(10^{-8}\) relative objective tolerance. This separates a decision to invest more calls from a solver termination test. It does not calibrate the value of future calls. A large irreducible error can mask slow progress in a smaller component.

**A stall is a reason to try another point if possible.** The current equations may still fit. The sole finer-grid retry is available only for a pending fit with enough budget. For a start whose last overall solve ran into the budget at a stall or stale point and passed independent replay, perturb each free coordinate by a seeded sign times 25% of the larger of its magnitude and unit. Leave fixed coordinates untouched. Reject duplicates and nonfinite replacements. Other starts continue from their own saved vectors. Identical warm vectors fall back to the two original seeds. A retry must reach independent terminal agreement and preserve the incumbent's protected measurements before replacing it.

An arithmetic failure, inadmissible trajectory or coarse-grid error calls for a different response. The existing [start recovery](../src/autoformalism/research/feasible_starts.py) can look for a feasible point along segments toward registered seeds. A resolution disagreement prompts finer integration when budget permits. The optimizer also saves the best checkpoint at the original cutoff before granting an extension. If the extended answer fails independent replay, the earlier checkpoint gets its own replay. When restored it keeps every charge and loses any later solver termination claim.

## Budget and stopping guarantees

For candidate cap \(C\), each of two starts gets \(B=\min(2000,\lfloor C/2\rfloor)\) residual evaluations. Set \(R=\lfloor B/4\rfloor\) aside for one retry, \(P=B-R\), and \(F=\lfloor P/3\rfloor\). The overall solve has a soft cutoff \(P-F\) and may extend within \(P\). Rebuilding at a finer resolution takes from the same wallet.

* Before both overall fits agree, the protected feature fit can use at most \(F\) of what remains in \(P\). The retry reserve stays intact.
* After both overall fits agree, protection can draw on the entire remaining balance, including \(R\). The constrained optimizer still uses its own stopping conditions. Only the overall trust-region least-squares solve uses the progress monitor.
* If recovery is still needed, both starts get the same retry limit, the minimum of \(R\) and both remaining balances. Fewer than six calls per start rules out recovery. The retry cannot request another retry.

Every extension advances the evaluation boundary or stops. All charges for a start, including failed probes, extra grids, protected fits and declined retries, sum to at most \(B\). Summing across starts gives at most \(2B\le C\). Receipts are independently reconciled against each recorded attempt. Sensitivity calls are reported separately. Screening, independent replays and objective construction also take time. The matched ceiling controls search evaluations, with no guarantee of equal elapsed time or equal actual calls.

**Completion is a separate decision.** The existing agreement check requires both independent starts to report replayed endpoints consistent with solver termination. Where comparable, training NMSE, objective and protected score must each agree within a factor of 1.05 plus \(10^{-8}\). Required feature fits must also agree. Budget exhaustion and a saved nonterminal point cannot pass. Other checks on constraints, input responses and training evidence can still prevent admission. Agreement supplies no proof of global optimality or coefficient identification.

## Experimental design

Use the sealed two-parent search archive on coupled basins, CSTR easy and hard, and T2 easy and hard. For each benchmark use the full training fit and the four fitting complements. Four of 25 subsets lack a usable intervention or a matched comparison and have no finalists. Compare **both** finalists in each of the remaining 21 subsets. Include failures. At the tighter caps, separately compare the 11 historical strict winners, five from basins, five from CSTR easy and one from CSTR hard. This subset contains no T2 winners.

Each pair has the same equations, registered starts, data, numerical guards and per-candidate ceiling. The fixed implementation must reproduce the archived record exactly. This measures the final fitting stage in isolation. It does not rerank candidates, invoke another repair, issue a prediction on an omitted event or estimate a prospective change in accuracy. No official validation or test data enter the study.

## Results and recommendation

**Keep the fixed split as the default.** Under the ordinary cap all 16 eligible fits retained identical fitted models, and neither arm admitted another candidate. The experimental allocator spent 31.8% more optimizer evaluations. The one benefit came at an intermediate budget on a previously identified premature stop.

| Cohort | Fits per arm | Fixed agreement → progress agreement | Fixed eligible → progress eligible | Fixed calls → progress calls | Sensitivity calls, fixed → progress |
|---|---:|---:|---:|---:|---:|
| All finalists, cap 3,751 | 42 | 24 → 24 | 16 → 16 | 52,999 → 69,860 | 4,018 → 3,928 |
| Prior winners, cap 1,502 | 11 | 10 → 11 | 10 → 11 | 1,984 → 1,907 | 402 → 328 |
| Prior winners, cap 1,170 | 11 | 10 → 10 | 10 → 10 | 1,654 → 1,560 | 402 → 402 |

The same caps were enforced within each pair. Every fixed control reproduced its archived record. The complete summaries reproduced byte-for-byte on resume. These are comparisons on previously examined training subsets. The two smaller cohorts repeat the same equations, so pooling the three rows as independent trials would overstate the evidence.

| Ordinary cap | Candidates | Both arms agreed numerically | Eligible in both | Fixed calls | Progress calls |
|---|---:|---:|---:|---:|---:|
| Coupled basins | 10 | 9 | 9 | 364 | 364 |
| CSTR easy | 10 | 5 | 5 | 12,784 | 19,034 |
| CSTR hard | 10 | 10 | 2 | 9,084 | 9,084 |
| T2 easy | 6 | 0 | 0 | 15,118 | 22,500 |
| T2 hard | 6 | 0 | 0 | 15,649 | 18,878 |

Here eligibility means passing the strict checks for an individual finalist. The full protected pipeline has additional recovery and warning routes. These counts therefore give no estimate of the number of events it could forecast.

**What the extra work bought.** At the ordinary cap the monitor granted 199 extensions for progress and one for settling, across 44 overall solves including retries. None of those extended solves reached confirmed termination. Four T2-easy extensions lost resolution agreement. The earlier checkpoints replayed successfully in all four cases, retaining a starting point for diagnosis. Fourteen decisions had no feasible current iterate. Two of eight start recovery attempts found a sampled-feasible replacement. Neither invalid starts nor solver limits count as evidence of a plateau.

For example, on the full CSTR-easy fitting set, the second candidate's retained training NMSE fell from 0.00001303 to 0.00000843. Both starts were still limited by budget. The eligible first candidate already achieved 0.000000094. This illustrates two questions with different answers. Is this solver reducing loss? Is spending on this candidate likely to change the decision?

**Restart evidence.** No deliberate plateau restart occurred in the final 64 pairs. The [solver tests](../tests/test_fit_progress.py) exercise the restart path on a controlled nonlinear problem with an irreducible third trajectory. Enlarging that discrepancy triggers a stall in both starts, followed by two distinct perturbations. The bounded retry is declined. The tests check correct routing and cost accounting. They supply no evidence that the restart improves benchmark fits.

The next comparison should isolate the benefit of in-place continuation from the cost of unrestricted extensions. Compare one short extension with repeated extensions under the same ceilings, recording how many extra calls reach a verified endpoint or enable a protected repair. Preserve alternate mechanisms and unrestricted recovery whenever the available bounds cover only one parameter block.

## Worked example of the spending decision

The [CSTR-hard fold 3 case](../output/orion-progress-20261218/verified-pilot/cstr-hard/fold-3/p02/12/fits/model.json) has 12 free coefficients. With 1,502 calls for the candidate, each start has 751. The original split allocated 376 to the overall fit, 188 to protecting individual features, and 187 to recovery. The extension unit is \(4(12+1)=52\) calls.

| Start | Improvement over four accepted steps, at successive cutoffs | Overall calls to termination | Protected calls to termination | Total |
|---|---|---:|---:|---:|
| First | 0.395%, 0.246%, 0.178%, 0.057% | 554 | 190 | 744 |
| Second | 0.338%, 0.105%, 0.026% | 488 | 191 | 679 |

Each improvement exceeded 0.01%. The optimizer kept its internal trust region through all extensions. After both starts agreed, the protected solves used some of the retry allowance and both finished. Total cost was **1,423** calls. The fixed split used 1,500 without confirming the endpoints. The difference in training NMSE was small, 0.00521852 versus 0.00521640. The useful gain was the independent confirmation. The candidate was already known to be recoverable from an earlier uninterrupted diagnostic, so this is a recovery check on a known failure.

At 1,170 calls, both overall fits were still improving when the primary ceiling of 439 per start was reached. The bounded retry could not confirm them. Even the earlier uninterrupted diagnostic exhausted this budget before its protected solves completed. This is evidence of limited resources for that solver path. It gives no reason to request an equation change.

## Reproduce or resume

From a checkout with the [earlier search archive](PHASE_C_BREADTH_PANEL.md), use the pinned environment and a new destination for a different source identity. Repeating the same command resumes completed candidates at the original identity.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_progress_fitting \
  --source output/orion-breadth-20261218/search \
  --out output/orion-progress-20261218/verified-pilot --workers 8
~~~
